require_relative "store"

def via_class
  Store.create
end

def via_constructor
  store = Store.new
  store.load
end

class Holder
  def initialize
    @store = Store.new
  end

  def run
    @store.load
  end
end

def via_factory
  Store.create.load
end
