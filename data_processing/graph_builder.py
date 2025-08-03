import numpy as np
import networkx as nx
from data_processing.bit_utils import float_to_bitstring

# Bit value maps
EXPONENT_WEIGHTS = {i: 2**i for i in range(8)}
FRACTION_WEIGHTS = {i: 2**(-(i + 1)) for i in range(23)}

def parse_bitstring(bitstring):
    """Splits a 32-bit string into (sign, exponent[], fraction[])."""
    return int(bitstring[0]), [int(b) for b in bitstring[1:9]], [int(b) for b in bitstring[9:]]

def build_subgraph_transition(prev_bits, curr_bits, weights, bucket_name, offset):
    """Handles transition rules 1–3 for exponent or fraction bits."""
    edges = []
    for i, (b0, b1) in enumerate(zip(prev_bits, curr_bits)):
        vi = weights[i]
        u = f"{offset+i}_t-1"
        v = f"{offset+i}_t"

        if b0 == 1 and b1 == 1:
            edges.append((u, v, vi))  # Hold (Rule 1)

        elif b0 == 0 and b1 == 1:  # Increase (Rule 2)
            donors = [j for j, val in enumerate(prev_bits) if val == 1 and curr_bits[j] == 0]
            allocated = 0
            for j in donors:
                vj = weights[j]
                if allocated + vj <= vi:
                    edges.append((f"{offset+j}_t-1", v, vj))
                    allocated += vj
            if allocated < vi:
                edges.append((f"{bucket_name}_t-1", v, vi - allocated))

        elif b0 == 1 and b1 == 0:  # Decrease (Rule 3)
            receivers = [j for j, val in enumerate(curr_bits) if val == 1 and prev_bits[j] == 0]
            allocated = 0
            for j in receivers:
                vj = weights[j]
                if allocated + vj <= vi:
                    edges.append((u, f"{offset+j}_t", vj))
                    allocated += vj
            if allocated < vi:
                edges.append((u, f"{bucket_name}_t", vi - allocated))
    return edges

def build_sign_transition(s0, s1):
    """Handles sign bit (Rule 4)."""
    edges = []
    if s0 == s1:
        edges.append(("sign_t-1", "sign_t", 1))
    else:
        edges.append(("sign_t-1", "sign_bucket_t", 1))
        edges.append(("sign_bucket_t-1", "sign_t", 1))
    return edges

def build_graph_transition(float0, float1):
    """Creates a directed temporal graph for a float transition from t−1 to t."""
    b0 = float_to_bitstring(float0)
    b1 = float_to_bitstring(float1)

    s0, e0, f0 = parse_bitstring(b0)
    s1, e1, f1 = parse_bitstring(b1)

    edges = []
    edges += build_sign_transition(s0, s1)
    edges += build_subgraph_transition(e0, e1, EXPONENT_WEIGHTS, "exp_bucket", offset=1)
    edges += build_subgraph_transition(f0, f1, FRACTION_WEIGHTS, "frac_bucket", offset=9)

    # Optionally build with NetworkX
    G = nx.DiGraph()
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)

    return G
