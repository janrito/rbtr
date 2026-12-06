pub struct Store {}

impl Store {
    pub fn load(&self) -> u32 {
        1
    }

    pub fn reload(&self) -> u32 {
        self.load()
    }

    pub fn create() -> Store {
        Store {}
    }
}
