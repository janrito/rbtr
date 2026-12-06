class Store
  def load
    1
  end

  def reload
    self.load
  end

  def self.create
    Store.new
  end
end
