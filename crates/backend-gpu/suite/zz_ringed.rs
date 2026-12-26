use std::path::Path;

/// The fires of two lanes, the first past a 32-row ring from its prompt on
/// and round it again, the second behind it: prompts alone, steps together,
/// and a prompt's rows beside a step.
pub fn past_the_ring() -> Vec<Vec<(u32, Vec<u32>)>> {
    let mut at = [0u32; 2];
    let mut run = |slot: u32, rows: u32| {
        let from = at[slot as usize];
        at[slot as usize] += rows;
        let token = |t: u32| (t * 37 + 11 + slot * 101) % 2000;
        (slot, (from..from + rows).map(token).collect::<Vec<u32>>())
    };
    let mut fires = vec![vec![run(0, 64)], vec![run(0, 26)], vec![run(1, 20)]];
    fires.extend((0..6).map(|_| vec![run(0, 1), run(1, 1)]));
    fires.push(vec![run(0, 1), run(1, 30)]);
    fires.extend((0..40).map(|_| vec![run(0, 1), run(1, 1)]));
    fires
}

/// The families that keep several kv rows a windowed layer, or two memories
/// over one row of ids: each cut and narrowed, every expert taken so no
/// rounding tips a route, its window 32 rows.
pub const RINGED: [(&str, &str); 3] = [
    (
        "deepseek4",
        "size=v4_flash,layers=6,experts=16,top_k=16,window=32,hidden=1024,vocab=2048,\
         moe_inter=256,shared_inter=256",
    ),
    (
        "ernie5",
        "size=flash,layers=8,experts=16,top_k=16,window=32,pool_ratio=32,hidden=1024,vocab=2048,\
         dense_inter=1024,moe_latent=256,moe_inter=256,shared_inter=256",
    ),
    (
        "hunyuan4",
        "size=v4p1_flash,layers=12,experts=16,top_k=16,window=32,hidden=1024,vocab=2048,\
         dense_inter=1024,latent=256,moe_inter=256,shared_inter=256,engram_base_vocab=20000",
    ),
];

/// Families whose forms no ringed one reaches: biased attention and sinks,
/// block picks a head, grouped routes, picks read back as tokens.
pub const OTHERS: [(&str, &str, &str); 11] = [
    (
        "muse_spark",
        "size=open,layers=4,experts=16,top_k=16,window=32,hidden=1024,q_heads=16,kv_heads=4,\
         vocab=2048,pooled=512,inter=256",
        "other",
    ),
    (
        "inkling2",
        "size=small,vision=false,layers=6,experts=16,top_k=16,window=32,extent=16,log_floor=12,\
         hidden=1024,heads=8,vocab=2048,embed_vocab=2048,moe_inter=256",
        "other",
    ),
    (
        "inkling",
        "size=small,layers=6,experts=16,top_k=16,window=32,global_extent=16,log_floor=12,\
         hidden=1024,heads=8,vocab=2048,embed_vocab=2048,dense_inter=1024,moe_inter=256",
        "other",
    ),
    (
        "minimax_m3",
        "size=m3,layers=4,dense_layers=1,experts=16,top_k=16,hidden=1024,q_heads=8,vocab=2048,\
         dense_inter=1024,inter=256,shared_inter=256,index_block=4,index_top_k=3",
        "other",
    ),
    (
        "deepseek3",
        "size=v3,layers=3,dense_layers=1,experts=16,top_k=8,hidden=1024,heads=8,vocab=2048,\
         dense_inter=1024,moe_inter=256,shared_inter=256",
        "other",
    ),
    (
        "glm5_next",
        "size=v5p3_flash,vision=false,layers=4,dense_layers=1,experts=16,top_k=16,hidden=1024,\
         vocab=2048,index_top_k=12,dense_inter=1024,moe_inter=256,shared_inter=256",
        "other",
    ),
    // Every expert taken: no route for a rounding to tip.
    (
        "deepseek3",
        "size=v3,layers=3,dense_layers=1,experts=16,top_k=16,hidden=1024,heads=8,vocab=2048,\
         dense_inter=1024,moe_inter=256,shared_inter=256",
        "all",
    ),
    // Every block picked, of 4 rows and then of the release's 128: what is
    // still apart is no pick's.
    (
        "minimax_m3",
        "size=m3,layers=4,dense_layers=1,experts=16,top_k=16,hidden=1024,q_heads=8,vocab=2048,\
         dense_inter=1024,inter=256,shared_inter=256,index_block=4,index_top_k=40",
        "all",
    ),
    (
        "minimax_m3",
        "size=m3,layers=4,dense_layers=1,experts=16,top_k=16,hidden=1024,q_heads=8,vocab=2048,\
         dense_inter=1024,inter=256,shared_inter=256,index_block=128,index_top_k=16",
        "wide",
    ),
    // Every key picked.
    (
        "glm5_next",
        "size=v5p3_flash,vision=false,layers=4,dense_layers=1,experts=16,top_k=16,hidden=1024,\
         vocab=2048,index_top_k=160,dense_inter=1024,moe_inter=256,shared_inter=256",
        "all",
    ),
    // The form that reads no picture: its positions are its tokens'.
    (
        "hunyuan4",
        "size=v4p1_flash,vision=false,layers=12,experts=16,top_k=16,window=32,hidden=1024,vocab=2048,\
         dense_inter=1024,latent=256,moe_inter=256,shared_inter=256,engram_base_vocab=20000",
        "text",
    ),
];

/// DeepSeek-V4.1's encoder and decoder, whose reads carry a replay floor.
pub const FLOORED: (&str, &str, &str) = (
    "deepseek4",
    "size=v4p1_flash,layers=24,experts=16,top_k=16,window=32,hidden=1024,heads=8,vocab=2048,\
     moe_inter=256,shared_inter=256,engram_base_vocab=20000,dspark_experts=16",
    "floored",
);

/// `family` of the arguments `args` spells (`k=v,k=v`).
pub fn narrowed(family: &str, args: &str) -> poem::star::Program {
    let more = std::env::var("ZZ_MORE").map_or_else(|_| args.to_string(), |more| format!("{args},{more}"));
    let args = more.as_str();
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let args = args.split(',').fold(poem::Args::new(), |args, arg| {
        let (key, value) = arg.trim().split_once('=').expect("an argument");
        let value = match value {
            "true" | "false" => poem::Arg::Bool(value == "true"),
            _ => (value.parse()).map_or_else(|_| poem::Arg::Str(value.into()), poem::Arg::Int),
        };
        args.with(key, value)
    });
    poem::star::Program::open(&poem::star::Source::dir(&models), &format!("{family}.poem"))
        .and_then(|program| program.with_args(&args))
        .unwrap_or_else(|why| panic!("`{family}` opens: {why:#}"))
}

/// The program that fills rows its picture marks.
pub const MARKED: &str = "unlimited_ocr(size=3b,layers=2,experts=16,top_k=16)";
/// The picture's first row, and the rows it lays: 16 rows of 16 blocks, each
/// closed by a row, then one that closes the picture.
pub const AT: usize = 4;
pub const LAID: usize = 16 * 17 + 1;

/// A picture as its fire holds it.
pub struct Still {
    pub patches: Vec<u8>,
    pub positions: Vec<i32>,
    pub routes: Vec<i32>,
    pub marks: Vec<i32>,
}

/// A picture of `seed` over a prompt of `rows` rows, `marked` or not.
pub fn still(seed: u32, rows: usize, marked: bool) -> Still {
    let (mut patches, mut positions) = (Vec::new(), Vec::new());
    for cell in 0..64 * 64usize {
        let (block, within) = (cell / 16, cell % 16);
        let (pr, pc) = (block / 16 * 4 + within / 4, block % 16 * 4 + within % 4);
        for at in 0..16 * 16 * 3 {
            let v = (pr * 131 + pc * 71 + at * 7) as u32 ^ seed.wrapping_mul(2_654_435_761);
            patches.push((v % 251) as u8);
        }
        positions.extend_from_slice(&[0, pr as i32, pc as i32]);
    }
    let routes = (0..64 * 64usize)
        .map(|k| {
            if k < 256 {
                (AT + k + k / 16) as i32
            } else {
                -1
            }
        })
        .collect();
    let mut marks = vec![0; rows];
    if marked {
        for row in 0..16 {
            marks[AT + row * 17 + 16] = 1;
        }
        marks[AT + LAID - 1] = 2;
    }
    Still {
        patches,
        positions,
        routes,
        marks,
    }
}

/// The fires of the picture's comparison: each lane's rows, a picture among
/// them or none. Lane 0 reads one first and is stepped, lane 1 a text, then
/// one of its own beside lane 0's step; lane 2 lane 0's prompt unmarked.
pub fn pictured() -> Vec<Vec<(u32, Vec<u32>, Option<Still>)>> {
    let ids = |from: u32, rows: usize| {
        (0..rows as u32)
            .map(|t| (from + t * 37) % 2000)
            .collect::<Vec<u32>>()
    };
    let whole = AT + LAID + 7;
    let mut fires = vec![
        vec![(0, ids(11, whole), Some(still(1, whole, true)))],
        vec![(1, ids(5, 20), None)],
    ];
    fires.extend((0..6).map(|n| vec![(0, ids(n, 1), None), (1, ids(n + 50, 1), None)]));
    fires.push(vec![
        (0, ids(77, 1), None),
        (3, ids(23, whole), Some(still(2, whole, true))),
    ]);
    fires.extend((0..6).map(|n| vec![(0, ids(n + 9, 1), None), (3, ids(n + 70, 1), None)]));
    fires.push(vec![(2, ids(11, whole), Some(still(1, whole, false)))]);
    fires
}
