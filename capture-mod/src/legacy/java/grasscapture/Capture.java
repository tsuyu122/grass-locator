package grasscapture;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.platform.NativeImage;
import com.mojang.blaze3d.platform.Window;
import java.io.File;
import java.io.Reader;
import java.lang.reflect.Field;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.CompletableFuture;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.client.renderer.block.model.BakedQuad;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.client.resources.model.BakedModel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.LevelSettings;
import net.minecraft.world.level.LevelType;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.dimension.DimensionType;
import org.lwjgl.glfw.GLFW;

/**
 * The capture mod for 1.14.4 and 1.15.2: same jobs and same output as the one in src/main, for the
 * grass group only.
 */
public final class Capture {
    private static final Gson GSON = new GsonBuilder().create();

    public static final class Job {
        String name;
        int x, y, z;
        int radius = 24;
        double plants, relief, mix;
        boolean terrace;
        long sceneSeed;
        double camX, camZ, camHeight;
        float yaw, pitch;
        int fov = 70;
        int width = 1280, height = 720;
        int time = 6000;
    }

    private static final class Plan {
        String out;
        List<Job> jobs;
    }

    private enum Phase { BOOT, LOADING, SETUP, BUILD, SHOOT, DONE }

    private static Phase phase = Phase.BOOT;
    private static Plan plan;
    private static int index;
    private static int wait = 100;

    public static void tick(Minecraft mc) {
        String path = System.getProperty("capture.jobs");
        if (path == null || phase == Phase.DONE) return;
        try {
            step(mc, path);
        } catch (Exception e) {
            e.printStackTrace();
            phase = Phase.DONE;
            mc.stop();
        }
    }

    private static void step(Minecraft mc, String path) throws Exception {
        if (phase == Phase.BOOT && !(mc.screen instanceof TitleScreen)) return;
        if (wait > 0) {
            wait--;
            return;
        }
        switch (phase) {
            case BOOT:
                try (Reader reader = Files.newBufferedReader(Paths.get(path))) {
                    plan = GSON.fromJson(reader, Plan.class);
                }
                Files.createDirectories(Paths.get(plan.out));
                mc.options.pauseOnLostFocus = false;
                mc.options.bobView = false;
                mc.options.renderDistance = 8;
                mc.options.gamma = 0.5;
                mc.options.hideGui = true;
                String name = "grasscapture-" + System.currentTimeMillis();
                mc.selectLevel(name, name,
                        new LevelSettings(1L, GameType.SPECTATOR, false, false, LevelType.FLAT));
                phase = Phase.LOADING;
                break;
            case LOADING:
                if (mc.player == null || mc.level == null || mc.getSingleplayerServer() == null) return;
                wait = 60;
                phase = Phase.SETUP;
                break;
            case SETUP:
                if (index >= plan.jobs.size()) {
                    phase = Phase.DONE;
                    mc.stop();
                    return;
                }
                setUp(mc, plan.jobs.get(index));
                wait = 20;
                phase = Phase.BUILD;
                break;
            case BUILD: {
                Job job = plan.jobs.get(index);
                MinecraftServer server = mc.getSingleplayerServer();
                CompletableFuture.runAsync(
                        () -> build(server.getLevel(DimensionType.OVERWORLD), job), server).join();
                wait = 100;  // time to mesh the new chunks
                phase = Phase.SHOOT;
                break;
            }
            case SHOOT:
                shoot(mc, plan.jobs.get(index));
                index++;
                phase = Phase.SETUP;
                break;
            default:
                break;
        }
    }

    private static Window window(Minecraft mc) throws ReflectiveOperationException {
        for (Field field : Minecraft.class.getDeclaredFields()) {
            if (field.getType() == Window.class) {
                field.setAccessible(true);
                return (Window) field.get(mc);
            }
        }
        throw new IllegalStateException("no window");
    }

    private static void setUp(Minecraft mc, Job job) throws ReflectiveOperationException {
        mc.options.fov = job.fov;
        GLFW.glfwSetWindowSize(window(mc).getWindow(), job.width, job.height);
        MinecraftServer server = mc.getSingleplayerServer();
        CompletableFuture.runAsync(() -> {
            for (String command : new String[] { "gamerule doDaylightCycle false",
                    "gamerule doWeatherCycle false", "gamerule randomTickSpeed 0",
                    "gamerule doMobSpawning false", "weather clear", "time set " + job.time }) {
                server.getCommands().performCommand(server.createCommandSourceStack(), command);
            }
            ServerPlayer player = server.getPlayerList().getPlayers().get(0);
            player.setGameMode(GameType.SPECTATOR);
            double feet = job.y + 1 + job.camHeight - player.getEyeHeight();
            player.connection.teleport(job.x + job.camX, feet, job.z + job.camZ, job.yaw, job.pitch);
        }, server).join();
    }

    private static void build(ServerLevel level, Job job) {
        Random random = new Random(job.sceneSeed);
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        int flags = 2 | 16;  // tell clients, keep shapes as placed
        Block[] others = { Blocks.GRASS_PATH, Blocks.DIRT, Blocks.SAND };
        double angle = random.nextDouble() * Math.PI * 2;
        for (int dx = -job.radius; dx <= job.radius; dx++) {
            for (int dz = -job.radius; dz <= job.radius; dz++) {
                boolean raised = random.nextDouble() < job.relief;
                boolean plant = random.nextDouble() < job.plants;
                Block surface = Blocks.GRASS_BLOCK;
                long patch = job.sceneSeed * 31 + ((dx >> 1) * 1000003L) + (dz >> 1);
                Random patchRandom = new Random(patch);
                patchRandom.nextInt();
                if (patchRandom.nextDouble() < job.mix) {
                    surface = others[patchRandom.nextInt(others.length)];
                }
                int top = job.y + (raised ? 1 : 0);
                if (job.terrace) {
                    double side = dx * Math.cos(angle) + dz * Math.sin(angle);
                    if (side > 4) top = job.y + 1;
                    if (side < -4) top = job.y - 1;
                }
                for (int y = job.y - 3; y <= job.y + 2; y++) {
                    pos.set(job.x + dx, y, job.z + dz);
                    Block block = y < top ? Blocks.DIRT : y == top ? surface : Blocks.AIR;
                    if (y == top + 1 && plant && surface == Blocks.GRASS_BLOCK) block = Blocks.GRASS;
                    level.setBlock(pos, block.defaultBlockState(), flags);
                }
            }
        }
    }

    private static void shoot(Minecraft mc, Job job) throws Exception {
        File image = new File(plan.out, job.name + ".png");
        RenderTarget target = mc.getMainRenderTarget();
        try (NativeImage shot = Screenshot.takeScreenshot(target.width, target.height, target)) {
            shot.writeToFile(image);
        }
        Camera camera = mc.gameRenderer.getMainCamera();
        Map<String, Object> truth = new LinkedHashMap<>();
        truth.put("version", net.minecraft.SharedConstants.getCurrentVersion().getName());
        truth.put("camera", new double[] {
                camera.getPosition().x, camera.getPosition().y, camera.getPosition().z });
        truth.put("yaw", camera.getYRot());
        truth.put("pitch", camera.getXRot());
        truth.put("fov", job.fov * 1.1);  // these versions widen the view while flying
        truth.put("width", target.width);
        truth.put("height", target.height);
        truth.put("plants", job.plants);
        truth.put("relief", job.relief);
        truth.put("mix", job.mix);
        truth.put("ground", job.y);
        truth.put("blocks", topFaces(mc, job));
        Files.write(Paths.get(plan.out, job.name + ".json"), GSON.toJson(truth).getBytes("UTF-8"));
        System.out.println("[grasscapture] " + (index + 1) + "/" + plan.jobs.size() + " " + job.name);
    }

    private static TextureAtlasSprite sprite(BakedQuad quad) throws ReflectiveOperationException {
        for (Class<?> type = quad.getClass(); type != null; type = type.getSuperclass()) {
            for (Field field : type.getDeclaredFields()) {
                if (field.getType() == TextureAtlasSprite.class) {
                    field.setAccessible(true);
                    return (TextureAtlasSprite) field.get(quad);
                }
            }
        }
        throw new IllegalStateException("no sprite");
    }

    private static List<Object> topFaces(Minecraft mc, Job job) throws ReflectiveOperationException {
        List<Object> blocks = new ArrayList<>();
        Random random = new Random();
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        for (int dx = -job.radius; dx <= job.radius; dx++) {
            for (int dz = -job.radius; dz <= job.radius; dz++) {
                for (int y = job.y - 1; y <= job.y + 1; y++) {
                    pos.set(job.x + dx, y, job.z + dz);
                    BlockState state = mc.level.getBlockState(pos);
                    String id = null;
                    if (state.getBlock() == Blocks.GRASS_BLOCK) id = "grass";
                    if (state.getBlock() == Blocks.GRASS_PATH) id = "path";
                    if (state.getBlock() == Blocks.DIRT) id = "dirt";
                    if (state.getBlock() == Blocks.SAND) id = "sand";
                    BlockPos up = pos.above();
                    if (id == null || mc.level.getBlockState(up).isSolidRender(mc.level, up)) continue;
                    BakedModel model = mc.getBlockRenderer().getBlockModel(state);
                    for (Direction side : new Direction[] { Direction.UP, null }) {
                        random.setSeed(state.getSeed(pos));
                        for (BakedQuad quad : model.getQuads(state, side, random)) {
                            if (quad.getDirection() != Direction.UP) continue;
                            TextureAtlasSprite sprite = sprite(quad);
                            int[] data = quad.getVertices();
                            int stride = data.length / 4;  // position, colour, uv, ...
                            float[] uv = new float[16];
                            for (int i = 0; i < 4; i++) {
                                int o = i * stride;
                                uv[i * 4] = Float.intBitsToFloat(data[o]);
                                uv[i * 4 + 1] = Float.intBitsToFloat(data[o + 2]);
                                uv[i * 4 + 2] = (Float.intBitsToFloat(data[o + 4]) - sprite.getU0())
                                        / (sprite.getU1() - sprite.getU0());
                                uv[i * 4 + 3] = (Float.intBitsToFloat(data[o + 5]) - sprite.getV0())
                                        / (sprite.getV1() - sprite.getV0());
                            }
                            Map<String, Object> block = new LinkedHashMap<>();
                            block.put("p", new int[] { pos.getX(), pos.getY(), pos.getZ() });
                            block.put("id", id);
                            block.put("uv", uv);
                            blocks.add(block);
                        }
                    }
                }
            }
        }
        return blocks;
    }
}
