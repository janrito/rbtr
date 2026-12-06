package main

type Store struct{}

func (s *Store) Load() int {
	return 1
}

func (s *Store) Reload() int {
	return s.Load()
}

func NewStore() *Store {
	return &Store{}
}
