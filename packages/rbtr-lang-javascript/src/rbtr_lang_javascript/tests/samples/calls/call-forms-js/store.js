export class Store {
    load() {
        return 1;
    }

    reload() {
        return this.load();
    }

    static create() {
        return new Store();
    }
}
