export class Store {
  load(): number {
    return 1;
  }

  reload(): number {
    return this.load();
  }

  static create(): Store {
    return new Store();
  }
}
