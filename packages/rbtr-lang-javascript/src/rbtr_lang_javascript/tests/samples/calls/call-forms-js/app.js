import { Store } from "./store.js";

export function viaStatic() {
    return Store.create();
}

export function viaConstructor() {
    const store = new Store();
    return store.load();
}
