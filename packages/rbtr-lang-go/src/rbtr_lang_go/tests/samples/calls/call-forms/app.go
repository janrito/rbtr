package main

func viaParam(store *Store) int {
	return store.Load()
}

func viaLiteral() int {
	store := &Store{}
	return store.Load()
}

func viaVar() int {
	var store Store
	return store.Load()
}

type Holder struct {
	store *Store
}

func (h *Holder) Run() int {
	return h.store.Load()
}

func viaFactory() int {
	return NewStore().Load()
}
