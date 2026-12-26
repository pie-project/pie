use super::*;

#[test]
fn mapped_weights_only_count_real_copies_as_private() {
    let device = Context::bind().expect("a Metal device");
    let map = Mapping::of(std::env::current_exe().unwrap()).unwrap();
    let page = mapping::page() as u64;
    let view = mapping::Cut::around(&map, 0, page);
    let mut weights = Weights {
        partition: (0, 1),
        store: Store::zeroed(&device, &[], page).unwrap(),
        mapped: vec![Buffer::window(&device, map.clone(), view).unwrap()],
        table: WeightTable::default(),
        banks: BTreeMap::new(),
        bank_region: None,
        zero_plane: 0,
        decoded: Vec::new(),
        hosted: BTreeMap::new(),
        filed: BTreeMap::from([(0, (map, page, page))]),
        unchecked: None,
        shares: BTreeMap::new(),
        pieces: BTreeMap::new(),
        window_ceiling: None,
        places: Vec::new(),
    };
    let handles = Handles::new();
    let handle = handles.bind(&weights.mapped[0], 0, page).unwrap();
    weights
        .open_filed(&device, &handles, 0, handle, None, true)
        .unwrap()
        .unwrap();
    weights.filed.remove(&0);

    assert_eq!(weights.bytes(), 2 * page);
    assert_eq!(weights.private_bytes(), 0);

    weights
        .hosted
        .insert(1, Buffer::zeroed(&device, page).unwrap());
    assert_eq!(weights.private_bytes(), page);
}
