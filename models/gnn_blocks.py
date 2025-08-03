from keras import layers

def build_gnn_branch(inputs):
    """
    A placeholder GNN block. You can use GAT, GCN, or GraphSAGE depending on the library.
    """
    # This is a dummy MLP; replace with GraphConv, GAT, or custom GNN later
    x = layers.TimeDistributed(layers.Dense(32, activation="relu"))(inputs)
    x = layers.TimeDistributed(layers.GlobalAveragePooling1D())(x)
    return layers.Flatten()(x)
