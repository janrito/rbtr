use crate::store::Store;

pub fn via_static() -> Store {
    Store::create()
}

pub fn via_param(store: Store) -> u32 {
    store.load()
}

pub fn via_ref(store: &Store) -> u32 {
    store.load()
}

pub fn via_mut(store: &mut Store) -> u32 {
    store.load()
}

pub fn via_literal() -> u32 {
    let store = Store {};
    store.load()
}

pub fn via_annotated() -> u32 {
    let store: Store = Store::create();
    store.load()
}

pub struct Holder {
    store: Store,
}

impl Holder {
    pub fn run(&self) -> u32 {
        self.store.load()
    }
}

pub fn via_factory() -> u32 {
    Store::create().load()
}
