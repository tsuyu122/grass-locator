package grasscapture;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.mojang.blaze3d.platform.NativeImage;
import java.io.File;
import java.io.Reader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Options;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.Screenshot;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.client.renderer.block.model.BakedQuad;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.client.resources.model.BakedModel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.Holder;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.RandomSource;
import net.minecraft.world.flag.FeatureFlagSet;
import net.minecraft.world.Difficulty;
import net.minecraft.world.level.GameRules;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.LevelSettings;
import net.minecraft.world.level.WorldDataConfiguration;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.WorldDimensions;
import net.minecraft.world.level.levelgen.WorldOptions;
import net.minecraft.world.level.levelgen.presets.WorldPreset;
import net.minecraft.world.level.levelgen.presets.WorldPresets;

/**
 * Takes the screenshots listed in the file given by -Dcapture.jobs and writes the ground truth of
 * each one. All randomness lives in the Python script that writes the jobs; this class only builds
 * the scene, takes the picture and records what the game actually drew.
 */
public final class Capture {
    private static final Gson GSON = new GsonBuilder().create();

    public static final class Job {
        String name;
        int x, y, z;          // centre of the platform (y = ground block)
        int radius = 24;
        double plants;        // share of grass blocks with short grass on top
        double relief;        // share of columns raised by one block
        double mix;           // share of columns that are dirt path, dirt or sand
        String surface;       // "stone", "deepslate"...: the whole scene is made of this block
        boolean terrace;      // one side of the platform a block higher, the other a block lower
        long sceneSeed;
        double camX, camZ;    // camera offset from the centre
        double camHeight;     // eye height above the top of the ground
        float yaw, pitch;
        int fov = 70;
        int width = 1280, height = 720;
        int time = 6000;
        boolean f3;
        boolean hud;          // what a player sees: hotbar, crosshair and an item in hand
        String item;          // held in the main hand when hud is set
        int mobs;             // farm animals standing around on the platform
    }

    private static final class Plan {
        String out;
        List<Job> jobs;
    }

    private enum Phase { BOOT, LOADING, SETUP, SETTLE, SHOOT, DONE }

    private static Phase phase = Phase.BOOT;
    private static Plan plan;
    private static int index;
    private static int wait;
    private static boolean built;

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
        if (wait > 0) {
            wait--;
            return;
        }
        switch (phase) {
            case BOOT -> {
                if (!(mc.screen instanceof TitleScreen) || mc.getOverlay() != null) return;
                try (Reader reader = Files.newBufferedReader(Path.of(path))) {
                    plan = GSON.fromJson(reader, Plan.class);
                }
                Files.createDirectories(Path.of(plan.out));
                configure(mc);
                createWorld(mc);
                phase = Phase.LOADING;
            }
            case LOADING -> {
                if (mc.player == null || mc.level == null || mc.getSingleplayerServer() == null) return;
                wait = 40;
                phase = Phase.SETUP;
            }
            case SETUP -> {
                if (index >= plan.jobs.size()) {
                    phase = Phase.DONE;
                    mc.stop();
                    return;
                }
                setUp(mc, plan.jobs.get(index));
                built = false;
                wait = 20;
                phase = Phase.SETTLE;
            }
            case SETTLE -> {
                Job job = plan.jobs.get(index);
                if (!built) {
                    MinecraftServer server = mc.getSingleplayerServer();
                    server.submit(() -> {
                        build(server.overworld(), job);
                        spawnMobs(server.overworld(), job);
                    }).join();
                    built = true;
                    wait = 40;
                    return;
                }
                if (!allRendered(mc)) {
                    wait = 5;
                    return;
                }
                wait = 10;
                phase = Phase.SHOOT;
            }
            case SHOOT -> {
                shoot(mc, plan.jobs.get(index));
                index++;
                phase = Phase.SETUP;
            }
            default -> { }
        }
    }

    private static void configure(Minecraft mc) {
        mc.options.pauseOnLostFocus = false;
        mc.options.bobView().set(false);
        mc.options.fovEffectScale().set(0.0);
        mc.options.renderDistance().set(8);
        mc.options.gamma().set(0.5);
    }

    private static void createWorld(Minecraft mc) {
        LevelSettings settings = new LevelSettings("grasscapture", GameType.SPECTATOR, false,
                Difficulty.PEACEFUL, true, gameRules(), WorldDataConfiguration.DEFAULT);
        String name = "grasscapture-" + System.currentTimeMillis();
        // the argument is a RegistryAccess, or since 1.21.2 a plain registry lookup
        Function<Object, WorldDimensions> flat = access -> {
            Object presets = invoke(access, new String[] { "lookupOrThrow", "registryOrThrow" },
                    Registries.WORLD_PRESET);
            Object holder = invoke(presets, new String[] { "getHolderOrThrow", "getOrThrow" },
                    WorldPresets.FLAT);
            return ((WorldPreset) ((Holder<?>) holder).value()).createWorldDimensions();
        };
        WorldOptions options = new WorldOptions(1L, false, false);
        Object flows = mc.createWorldOpenFlows();
        for (Method method : flows.getClass().getMethods()) {
            if (!method.getName().equals("createFreshLevel")) continue;
            // 1.20.1 takes four arguments; later versions also take the screen to return to
            Object[] args = { name, settings, options, flat, mc.screen };
            try {
                method.invoke(flows, Arrays.copyOf(args, method.getParameterCount()));
            } catch (ReflectiveOperationException e) {
                throw new IllegalStateException(e);
            }
            return;
        }
        throw new IllegalStateException("createFreshLevel not found");
    }

    // The few calls that differ between game versions are made by name: this mod only ever runs
    // in the development client, where the official names are the ones in use.

    private static boolean allRendered(Minecraft mc) throws ReflectiveOperationException {
        Method method;
        try {
            method = LevelRenderer.class.getMethod("hasRenderedAllSections");
        } catch (NoSuchMethodException e) {
            method = LevelRenderer.class.getMethod("hasRenderedAllChunks");  // before 1.20.2
        }
        return (boolean) method.invoke(mc.levelRenderer);
    }

    private static void showDebug(Minecraft mc, boolean show) {
        try {
            try {
                Object overlay = Minecraft.class.getMethod("getDebugOverlay").invoke(mc);
                boolean shown = (boolean) overlay.getClass().getMethod("showDebugScreen")
                        .invoke(overlay);
                if (shown != show) overlay.getClass().getMethod("toggleOverlay").invoke(overlay);
            } catch (NoSuchMethodException e) {  // before 1.20.2
                Options.class.getField("renderDebug").setBoolean(mc.options, show);
            }
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }

    private static Block block(String name) {
        // getValue since 1.21.2, get before
        return (Block) invoke(BuiltInRegistries.BLOCK, new String[] { "getValue", "get" },
                ResourceLocation.tryParse("minecraft:" + name));
    }

    private static GameRules gameRules() {
        try {
            try {
                return GameRules.class.getConstructor().newInstance();
            } catch (NoSuchMethodException e) {  // 1.21.2 on
                return GameRules.class.getConstructor(FeatureFlagSet.class)
                        .newInstance(WorldDataConfiguration.DEFAULT.enabledFeatures());
            }
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }

    private static boolean hidesBelow(Minecraft mc, BlockState above, BlockPos pos) {
        for (Method method : above.getClass().getMethods()) {
            if (method.getName().equals("isSolidRender")) {
                Object[] args = { mc.level, pos };  // no arguments since 1.21.2
                try {
                    return (boolean) method.invoke(above,
                            Arrays.copyOf(args, method.getParameterCount()));
                } catch (ReflectiveOperationException e) {
                    throw new IllegalStateException(e);
                }
            }
        }
        throw new IllegalStateException("isSolidRender not found");
    }

    /** Calls the first of these methods that exists and accepts the arguments. */
    private static Object invoke(Object target, String[] names, Object... args) {
        for (String name : names) {
            for (Method method : target.getClass().getMethods()) {
                if (!method.getName().equals(name) || method.getParameterCount() != args.length) {
                    continue;
                }
                Class<?>[] types = method.getParameterTypes();
                boolean fits = true;
                for (int i = 0; i < args.length; i++) fits &= types[i].isInstance(args[i]);
                if (!fits) continue;
                try {
                    method.setAccessible(true);
                    return method.invoke(target, args);
                } catch (ReflectiveOperationException e) {
                    throw new IllegalStateException(e);
                }
            }
        }
        throw new IllegalStateException("no method " + String.join("/", names));
    }

    private static void setUp(Minecraft mc, Job job) {
        mc.options.hideGui = !job.f3 && !job.hud;
        mc.options.fov().set(job.fov);
        showDebug(mc, job.f3);
        if (mc.getWindow().getWidth() != job.width || mc.getWindow().getHeight() != job.height) {
            mc.getWindow().setWindowed(job.width, job.height);
        }
        MinecraftServer server = mc.getSingleplayerServer();
        server.submit(() -> {
            ServerLevel level = server.overworld();
            level.getGameRules().getRule(GameRules.RULE_DAYLIGHT).set(false, server);
            level.getGameRules().getRule(GameRules.RULE_WEATHER_CYCLE).set(false, server);
            level.getGameRules().getRule(GameRules.RULE_RANDOMTICKING).set(0, server);
            level.getGameRules().getRule(GameRules.RULE_DOMOBSPAWNING).set(false, server);
            level.setDayTime(job.time);
            ServerPlayer player = server.getPlayerList().getPlayers().get(0);
            // spectators have neither a hotbar nor a hand
            player.setGameMode(job.hud ? GameType.CREATIVE : GameType.SPECTATOR);
            player.getAbilities().flying = true;
            player.onUpdateAbilities();
            player.getInventory().clearContent();
            if (job.hud && job.item != null) {
                run(server, "item replace entity @p weapon.mainhand with minecraft:" + job.item);
                player.getInventory().selected = 0;
            }
            run(server, "kill @e[type=!minecraft:player]");
            double feet = job.y + 1 + job.camHeight - player.getEyeHeight();
            player.connection.teleport(job.x + job.camX, feet, job.z + job.camZ, job.yaw,
                    job.pitch);
        }).join();
    }

    private static void run(MinecraftServer server, String command) {
        server.getCommands().performPrefixedCommand(
                server.createCommandSourceStack().withSuppressedOutput(), command);
    }

    /** Animals without AI on the blocks around the camera, hiding some of the ground. */
    private static void spawnMobs(ServerLevel level, Job job) {
        Random random = new Random(job.sceneSeed ^ 0x5eed);
        String[] kinds = { "cow", "sheep", "pig", "chicken" };
        for (int n = 0; n < job.mobs; n++) {
            run(level.getServer(), String.format(java.util.Locale.ROOT,
                    "summon minecraft:%s %.2f %d %.2f {NoAI:1b,Rotation:[%.1ff,0f]}",
                    kinds[random.nextInt(kinds.length)],
                    job.x + job.camX + random.nextDouble() * 12 - 6, job.y + 2,
                    job.z + job.camZ + random.nextDouble() * 12 - 6,
                    random.nextDouble() * 360));
        }
    }

    private static void build(ServerLevel level, Job job) {
        Random random = new Random(job.sceneSeed);
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        int flags = Block.UPDATE_CLIENTS | Block.UPDATE_KNOWN_SHAPE;
        Block[] others = { Blocks.DIRT_PATH, Blocks.DIRT, Blocks.SAND };
        Block solid = job.surface == null ? null
                : block(job.surface);
        // renamed in 1.20.3; a missing name gives air
        Block grassPlant = block("short_grass") != Blocks.AIR ? block("short_grass") : block("grass");
        double angle = random.nextDouble() * Math.PI * 2;
        for (int dx = -job.radius; dx <= job.radius; dx++) {
            for (int dz = -job.radius; dz <= job.radius; dz++) {
                boolean raised = random.nextDouble() < job.relief;
                boolean plant = random.nextDouble() < job.plants;
                Block surface = Blocks.GRASS_BLOCK;
                // Patches of 2x2 columns, like the paths of a village.
                long patch = job.sceneSeed * 31 + ((dx >> 1) * 1000003L) + (dz >> 1);
                Random patchRandom = new Random(patch);
                patchRandom.nextInt();
                if (patchRandom.nextDouble() < job.mix) surface = others[patchRandom.nextInt(others.length)];
                if (solid != null) surface = solid;
                int top = job.y + (raised ? 1 : 0);
                if (job.terrace) {
                    double side = dx * Math.cos(angle) + dz * Math.sin(angle);
                    if (side > 4) top = job.y + 1;
                    if (side < -4) top = job.y - 1;
                }
                for (int y = job.y - 3; y <= job.y + 2; y++) {
                    pos.set(job.x + dx, y, job.z + dz);
                    Block below = solid != null ? solid : Blocks.DIRT;
                    Block block = y < top ? below : y == top ? surface : Blocks.AIR;
                    if (y == top + 1 && plant && surface == Blocks.GRASS_BLOCK) block = grassPlant;
                    level.setBlock(pos, block.defaultBlockState(), flags);
                }
            }
        }
    }

    private static void shoot(Minecraft mc, Job job) throws Exception {
        File image = new File(plan.out, job.name + ".png");
        try (NativeImage shot = Screenshot.takeScreenshot(mc.getMainRenderTarget())) {
            shot.writeToFile(image);
        }

        Camera camera = mc.gameRenderer.getMainCamera();
        Map<String, Object> truth = new LinkedHashMap<>();
        truth.put("version", net.minecraft.SharedConstants.getCurrentVersion().getName());
        truth.put("camera", new double[] {
                camera.getPosition().x, camera.getPosition().y, camera.getPosition().z });
        truth.put("yaw", camera.getYRot());
        truth.put("pitch", camera.getXRot());
        truth.put("fov", job.fov);
        truth.put("width", mc.getMainRenderTarget().width);
        truth.put("height", mc.getMainRenderTarget().height);
        truth.put("plants", job.plants);
        truth.put("relief", job.relief);
        truth.put("mix", job.mix);
        truth.put("ground", job.y);
        truth.put("blocks", topFaces(mc, job));
        Files.writeString(Path.of(plan.out, job.name + ".json"), GSON.toJson(truth));
        System.out.println("[grasscapture] " + (index + 1) + "/" + plan.jobs.size() + " " + job.name);
    }

    /** Every exposed top face: block position, block id and the UVs the game uses (x, z, u, v). */
    private static List<Object> topFaces(Minecraft mc, Job job) {
        List<Object> blocks = new ArrayList<>();
        RandomSource random = RandomSource.create();
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        for (int dx = -job.radius; dx <= job.radius; dx++) {
            for (int dz = -job.radius; dz <= job.radius; dz++) {
                for (int y = job.y - 1; y <= job.y + 1; y++) {
                    pos.set(job.x + dx, y, job.z + dz);
                    BlockState state = mc.level.getBlockState(pos);
                    String id = null;
                    if (state.is(Blocks.GRASS_BLOCK)) id = "grass";
                    if (state.is(Blocks.DIRT_PATH)) id = "path";
                    if (state.is(Blocks.DIRT)) id = "dirt";
                    if (state.is(Blocks.SAND)) id = "sand";
                    if (state.is(Blocks.STONE)) id = "stone";
                    if (state.is(Blocks.DEEPSLATE)) id = "deepslate";
                    if (state.is(Blocks.BEDROCK)) id = "bedrock";
                    if (state.is(Blocks.NETHERRACK)) id = "netherrack";
                    BlockState above = mc.level.getBlockState(pos.above());
                    if (id == null || hidesBelow(mc, above, pos.above())) continue;
                    BakedModel model = mc.getBlockRenderer().getBlockModel(state);
                    // Full cubes list the top under Direction.UP, lower ones (paths) under null.
                    for (Direction side : new Direction[] { Direction.UP, null }) {
                        random.setSeed(state.getSeed(pos));
                        for (BakedQuad quad : model.getQuads(state, side, random)) {
                            if (quad.getDirection() != Direction.UP) continue;
                            TextureAtlasSprite sprite = quad.getSprite();
                            int[] data = quad.getVertices();
                            float[] uv = new float[16];
                            for (int i = 0; i < 4; i++) {
                                int o = i * 8;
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
