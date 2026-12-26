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
pub const RINGED: [(&str, &str); 1] = [(
    "mistral5",
    "size=nano,pattern=M-M*EMEM-M*E,experts=16,top_k=16,hidden=1024,vocab=2048,inter=1024,heads=4,\
     gdp_heads=8,latent=256,moe_inter=256,shared_inter=256",
)];

/// `family` of the arguments `args` spells (`k=v,k=v`).
pub fn narrowed(family: &str, args: &str) -> poem::star::Program {
    let models = std::path::PathBuf::from(std::env::var("ZZ_MODELS").unwrap());
    let args = args.split(',').fold(poem::Args::new(), |args, arg| {
        let (key, value) = arg.trim().split_once('=').expect("an argument");
        let value = (value.parse()).map_or_else(|_| poem::Arg::Str(value.into()), poem::Arg::Int);
        args.with(key, value)
    });
    poem::star::Program::open(&poem::star::Source::dir(&models), &format!("{family}.poem"))
        .and_then(|program| program.with_args(&args))
        .unwrap_or_else(|why| panic!("`{family}` opens: {why:#}"))
}
