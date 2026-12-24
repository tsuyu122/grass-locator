//! Block variant pick (Java 1.13 onwards) and CPU search for the position that explains a
//! pattern read from a screenshot. Fallback for machines without an OpenCL GPU.
//!
//! Algorithm reference: CoordsFinder (MIT), https://github.com/earmarks/CoordsFinder
//!
//! Usage:
//!   grass-core predict [--modern] < positions.txt   (lines "x y z" -> the game's number 0..15)
//!   grass-core search obs.txt [--x A B] [--y A B] [--z A B] [--threads N] [--limit P] [--top K] [--modern]
//!
//! --modern selects the pick of 1.21.2 and later.
//!
//! obs.txt has one line per block read: "dx dy dz lut p0 ... p15". lut holds 16 two-bit fields
//! that turn the game's number into the block's appearance k; p[4t + k] is the penalty (integer
//! >= 0) for appearance k when the reader's frame is turned t x 90 degrees from the world.
//! Offsets are relative, in the reader's frame.

use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::Mutex;

#[inline(always)]
fn number(x: i32, y: i32, z: i32, modern: bool) -> u32 {
    let l = (x.wrapping_mul(3129871) as i64) ^ (z as i64).wrapping_mul(116129781) ^ (y as i64);
    let l = l
        .wrapping_mul(l)
        .wrapping_mul(42317861)
        .wrapping_add(l.wrapping_mul(11));
    let seed = (l >> 16) as u64;
    if modern {
        // Random(seed).nextInt(16): the top bits of the first step
        let state = (seed ^ 0x5DEECE66D).wrapping_mul(0x5DEECE66D).wrapping_add(0xB);
        return (state >> 44) as u32 & 15;
    }
    // java.util.Random(seed).nextLong() truncated to int is its second next(32).
    let state = (seed ^ 0x5DEECE66D)
        .wrapping_mul(0xBB20B4600A69)
        .wrapping_add(0x40942DE6BA);
    let n = (state >> 16) as u32 as i32;
    n.wrapping_abs() as u32 & 15
}

#[derive(Clone, Copy)]
struct Obs {
    dx: i32,
    dy: i32,
    dz: i32,
    lut: u32,
    pen: [[u32; 4]; 4],
}

/// Offsets of an observation as seen from a reader frame turned `turns` x 90 degrees.
fn orient(obs: &Obs, turns: usize) -> Obs {
    let (mut dx, mut dz) = (obs.dx, obs.dz);
    for _ in 0..turns {
        (dx, dz) = (-dz, dx);
    }
    Obs { dx, dz, ..*obs }
}

#[derive(Clone, Copy)]
struct Hit {
    penalty: u32,
    x: i32,
    y: i32,
    z: i32,
    turns: usize,
}

struct Range {
    x: (i32, i32),
    y: (i32, i32),
    z: (i32, i32),
}

struct Result_ {
    hits: Vec<Hit>,
    under_limit: u64,
}

fn search(
    obs: &[Obs],
    range: &Range,
    threads: usize,
    limit: u32,
    top: usize,
    modern: bool,
) -> Result_ {
    let oriented: Vec<Vec<Obs>> = (0..4)
        .map(|t| obs.iter().map(|o| orient(o, t)).collect())
        .collect();
    let next_x = AtomicI32::new(range.x.0);
    let bound = AtomicU32::new(limit);
    let found = Mutex::new(Result_ { hits: Vec::new(), under_limit: 0 });

    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let x0 = next_x.fetch_add(64, Ordering::Relaxed);
                if x0 > range.x.1 {
                    break;
                }
                let mut local: Vec<Hit> = Vec::new();
                for x in x0..=(x0 + 63).min(range.x.1) {
                    for z in range.z.0..=range.z.1 {
                        let max = bound.load(Ordering::Relaxed);
                        for (turns, list) in oriented.iter().enumerate() {
                            for y in range.y.0..=range.y.1 {
                                let mut penalty = 0;
                                for o in list {
                                    let n = number(x + o.dx, y + o.dy, z + o.dz, modern);
                                    penalty += o.pen[turns][(o.lut >> (2 * n) & 3) as usize];
                                    if penalty > max {
                                        break;
                                    }
                                }
                                if penalty <= max {
                                    local.push(Hit { penalty, x, y, z, turns });
                                }
                            }
                        }
                    }
                }
                if !local.is_empty() {
                    let mut all = found.lock().unwrap();
                    all.under_limit += local.len() as u64;
                    all.hits.extend(local);
                    all.hits.sort_by_key(|h| h.penalty);
                    all.hits.truncate(top);
                    if all.hits.len() == top {
                        bound.fetch_min(all.hits[top - 1].penalty, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    found.into_inner().unwrap()
}

fn numbers(line: &str) -> Vec<i64> {
    line.split_whitespace()
        .map(|v| v.parse().expect("invalid number"))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("predict") => {
            let modern = args.iter().any(|a| a == "--modern");
            let mut out = std::io::BufWriter::new(std::io::stdout().lock());
            for line in std::io::stdin().lock().lines() {
                let v = numbers(&line.unwrap());
                writeln!(out, "{}", number(v[0] as i32, v[1] as i32, v[2] as i32, modern)).unwrap();
            }
        }
        Some("search") => {
            let text = std::fs::read_to_string(&args[1]).expect("cannot read the observations file");
            let obs: Vec<Obs> = text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| {
                    let v = numbers(l);
                    Obs {
                        dx: v[0] as i32,
                        dy: v[1] as i32,
                        dz: v[2] as i32,
                        lut: v[3] as u32,
                        pen: std::array::from_fn(|t| std::array::from_fn(|k| v[4 + 4 * t + k] as u32)),
                    }
                })
                .collect();

            let mut range = Range { x: (-10_000, 10_000), y: (50, 130), z: (-10_000, 10_000) };
            let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            let mut limit = 0;
            let mut top = 5;
            let mut modern = false;
            let mut rest = args[2..].iter();
            while let Some(flag) = rest.next() {
                let mut next = || -> i64 { rest.next().expect("missing value").parse().unwrap() };
                match flag.as_str() {
                    "--x" => range.x = (next() as i32, next() as i32),
                    "--y" => range.y = (next() as i32, next() as i32),
                    "--z" => range.z = (next() as i32, next() as i32),
                    "--threads" => threads = next() as usize,
                    "--limit" => limit = next() as u32,
                    "--top" => top = next() as usize,
                    "--modern" => modern = true,
                    other => panic!("unknown option: {other}"),
                }
            }

            let result = search(&obs, &range, threads, limit, top, modern);
            for h in &result.hits {
                println!("hit {} {} {} {} {}", h.penalty, h.x, h.y, h.z, h.turns);
            }
            println!("under_limit {}", result.under_limit);
        }
        _ => {
            eprintln!("usage: grass-core predict | search <obs.txt> [options]");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_pick_recorded_from_the_game() {
        // (x, y, z, quarter turns) drawn by Minecraft 1.21.1; turns are the number modulo 4
        for (x, y, z, turns) in [
            (76792, 97, -77358, 2),
            (76820, 97, -77331, 3),
            (-55821, 114, -40500, 2),
            (-9890, 123, -7396, 3),
            (45341, 75, 32323, 0),
            (44482 - 11, 82, -91512, 0),
        ] {
            assert_eq!(number(x, y, z, false) % 4, turns, "{x} {y} {z}");
        }
    }

    #[test]
    fn both_algorithms_give_numbers_below_sixteen_and_differ() {
        let mut same = 0;
        for x in -500..500 {
            let (old, new) = (number(x, 64, -x, false), number(x, 64, -x, true));
            assert!(old < 16 && new < 16);
            same += u32::from(old == new);
        }
        assert!(same < 200, "{same} of 1000 picks agree");
    }

    #[test]
    fn turning_the_frame_four_times_changes_nothing() {
        let obs = Obs { dx: 3, dy: 1, dz: -2, lut: 0, pen: [[0; 4]; 4] };
        let quarter = orient(&obs, 1);
        assert_eq!((quarter.dx, quarter.dz), (2, 3));
        let full = orient(&obs, 4);
        assert_eq!((full.dx, full.dy, full.dz), (3, 1, -2));
    }

    #[test]
    fn the_thread_count_does_not_change_the_result() {
        let obs: Vec<Obs> = (0..6)
            .map(|n| Obs { dx: n, dy: 0, dz: -n, lut: 0xE4E4_E4E4, pen: [[0, 1, 2, 3]; 4] })
            .collect();
        let range = Range { x: (-300, 300), y: (60, 62), z: (-40, 40) };
        let one = search(&obs, &range, 1, 2, 1_000_000, false);
        let many = search(&obs, &range, 8, 2, 1_000_000, false);
        assert_eq!(one.under_limit, many.under_limit);
        let key = |h: &Hit| (h.penalty, h.x, h.y, h.z, h.turns);
        let sorted = |r: &Result_| {
            let mut all: Vec<_> = r.hits.iter().map(key).collect();
            all.sort_unstable();
            all
        };
        assert_eq!(sorted(&one), sorted(&many));
    }

    #[test]
    fn finds_a_synthetic_pattern_in_every_orientation() {
        let origin = (1234, 70, -5678);
        for (turns, modern) in (0..4).flat_map(|t| [(t, false), (t, true)]) {
            // The pattern as the reader would see it: its frame turned `turns` times from the world.
            // turned textures: appearance = number % 4, or number >> 2 since 1.21.2
            let lut = if modern { 0xFFAA_5500u32 } else { 0xE4E4_E4E4u32 };
            let obs: Vec<Obs> = (0..36)
                .map(|n| {
                    let (dx, dz) = (n % 6 - 3, n / 6 - 3);
                    let flat = Obs { dx, dy: 0, dz, lut, pen: [[0; 4]; 4] };
                    let world = orient(&flat, turns);
                    let n = number(origin.0 + world.dx, origin.1, origin.2 + world.dz, modern);
                    let k = (lut >> (2 * n) & 3) as usize;
                    let seen = (k + 4 - turns) % 4;
                    let pen = std::array::from_fn(|t| {
                        std::array::from_fn(|k| if (k + 4 - t) % 4 == seen { 0 } else { 10 })
                    });
                    Obs { pen, ..flat }
                })
                .collect();
            let range = Range { x: (1000, 1500), y: (60, 80), z: (-6000, -5500) };
            let result = search(&obs, &range, 4, 30, 3, modern);
            assert_eq!(result.under_limit, 1);
            let hit = result.hits[0];
            assert_eq!((hit.x, hit.y, hit.z, hit.turns), (origin.0, origin.1, origin.2, turns));
        }
    }
}
