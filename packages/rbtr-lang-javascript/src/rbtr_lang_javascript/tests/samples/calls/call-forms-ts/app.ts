import { Store } from "./store";

export function viaStatic(): Store {
  return Store.create();
}

export function viaParam(store: Store): number {
  return store.load();
}

export function viaConstructor(): number {
  const store = new Store();
  return store.load();
}

export function viaAnnotated(): number {
  const store: Store = Store.create();
  return store.load();
}

export class Holder {
  store: Store = new Store();

  run(): number {
    return this.store.load();
  }
}

export function viaFactory(): number {
  return Store.create().load();
}
