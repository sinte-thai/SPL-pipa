import streamlit as st
import numpy as np
import pandas as pd
from scipy.linalg import null_space

st.set_page_config(page_title="Linear System Solver", page_icon="🧮", layout="wide")
st.title("🧮 Linear System Solver: Ax = b")


def analyze(A, b):
    """Classify Ax = b and compute the solution(s)."""
    n = A.shape[1]
    rank_A = int(np.linalg.matrix_rank(A))
    rank_Ab = int(np.linalg.matrix_rank(np.column_stack([A, b])))
    x_ls = np.linalg.lstsq(A, b, rcond=None)[0]
    residual = b - A @ x_ls

    if rank_A < rank_Ab:
        return {"status": "none", "rank_A": rank_A, "rank_Ab": rank_Ab,
                "x": x_ls, "residual": residual, "N": None, "n": n}

    N = null_space(A)  # columns form a basis of the null space
    status = "unique" if N.shape[1] == 0 else "infinite"
    return {"status": status, "rank_A": rank_A, "rank_Ab": rank_Ab,
            "x": x_ls, "residual": residual, "N": N, "n": n}


mode = st.radio("Input mode", ["Pipe network", "Free matrix"], horizontal=True)

zero_pipe_warning = False

if mode == "Pipe network":
    c1, c2 = st.columns(2)
    n_nodes = c1.number_input("Number of nodes", min_value=2, max_value=8, value=4)
    m_pipes = c2.number_input("Number of pipes", min_value=1, max_value=12, value=4)
    node_names = [chr(65 + i) for i in range(n_nodes)]  # A, B, C, ...

    st.subheader("Pipes")
    st.caption("Each pipe carries water from its start node to its end node. "
               "A pipe's value x > 0 means flow in that direction; x < 0 means reverse.")

    A = np.zeros((n_nodes, m_pipes))
    pipe_names = []
    for j in range(m_pipes):
        cols = st.columns([1, 2, 2])
        cols[0].markdown(f"**x{j + 1}**")
        u_idx = cols[1].selectbox("From", range(n_nodes), format_func=lambda i: node_names[i],
                                  index=j % n_nodes, key=f"from{j}")
        v_idx = cols[2].selectbox("To", range(n_nodes), format_func=lambda i: node_names[i],
                                  index=(j + 1) % n_nodes, key=f"to{j}")
        pipe_names.append(f"x{j + 1} ({node_names[u_idx]}→{node_names[v_idx]})")
        if u_idx == v_idx:
            zero_pipe_warning = True
        else:
            A[u_idx, j] = 1.0   # leaves the start node
            A[v_idx, j] = -1.0  # enters the end node

    st.subheader("Node values b (L/s)")
    st.caption("+ = water enters the network here, − = water leaves the network here.")
    b = np.zeros(n_nodes)
    for i, name in enumerate(node_names):
        cols = st.columns([1, 2])
        cols[0].markdown(f"**Node {name}**")
        b[i] = cols[1].number_input(f"b{i + 1}", value=0.0, step=5.0,
                                    label_visibility="collapsed", key=f"b{i}")
    row_labels = [f"Node {nm}" for nm in node_names]
    col_labels = [f"x{j + 1}" for j in range(m_pipes)]
    pipe_labels = pipe_names

else:
    c1, c2 = st.columns(2)
    m_eq = c1.number_input("Number of equations (rows)", min_value=1, max_value=8, value=4)
    n_var = c2.number_input("Number of unknowns (columns)", min_value=1, max_value=8, value=4)
    st.subheader("Enter matrix A and vector b")
    df0 = pd.DataFrame(np.zeros((m_eq, n_var)), columns=[f"x{j + 1}" for j in range(n_var)])
    df0["b"] = 0.0
    edited = st.data_editor(df0, num_rows="fixed", hide_index=True,
                            key=f"editor_{m_eq}_{n_var}")
    A = edited.iloc[:, :-1].to_numpy(dtype=float)
    b = edited["b"].to_numpy(dtype=float)
    col_labels = [f"x{j + 1}" for j in range(n_var)]
    pipe_labels = col_labels

st.divider()
if st.button("Calculate", type="primary", use_container_width=True):
    if zero_pipe_warning:
        st.warning("A pipe connects a node to itself, so it has no effect. Change its start or end node.")

    r = analyze(A, b)
    n = r["n"]
    st.write(f"**rank(A)** = {r['rank_A']}, **rank[A|b]** = {r['rank_Ab']}, "
             f"**unknowns** = {n}")

    if r["status"] == "none":
        st.error("**No solution.** rank(A) < rank[A|b], so the equations contradict each other. "
                 "Below is the closest fit (least squares) and how far off it is.")
        st.dataframe(pd.DataFrame({"Variable": col_labels, "Best fit": np.round(r["x"], 4)}),
                     hide_index=True)
        st.write(f"Residual size ‖b − Ax‖ = **{np.linalg.norm(r['residual']):.4f}**")
        st.write("Residual per equation:", np.round(r["residual"], 4).tolist())

    elif r["status"] == "unique":
        st.success("**Unique solution.** Every variable has exactly one value.")
        x = r["x"]
        df = pd.DataFrame({"Variable": pipe_labels, "Value": np.round(x, 4)})
        if mode == "Pipe network":
            df["Direction"] = ["Forward (≥ 0)" if v >= -1e-9 else "Reversed (< 0)" for v in x]
        st.dataframe(df, hide_index=True)
        st.write(f"Check ‖b − Ax‖ = {np.linalg.norm(b - A @ x):.2e} (should be ≈ 0)")

    else:
        N = r["N"]
        k = N.shape[1]
        st.info(f"**Infinitely many solutions.** The null space has dimension {k}, "
                f"so {k} value(s) can be chosen freely.")
        st.write("Null space basis (each column is a free direction):")
        st.dataframe(pd.DataFrame(np.round(N, 4), index=col_labels,
                                  columns=[f"v{i + 1}" for i in range(k)]))

        st.write("Choose the free parameters:")
        x_p = r["x"]
        t = np.zeros(k)
        for i in range(k):
            t[i] = st.slider(f"t{i + 1}", -100.0, 100.0, 0.0, 1.0, key=f"t{i}")
        x = x_p + N @ t
        df = pd.DataFrame({"Variable": pipe_labels, "Value": np.round(x, 4)})
        if mode == "Pipe network":
            df["Direction"] = ["Forward (≥ 0)" if v >= -1e-9 else "Reversed (< 0)" for v in x]
        st.dataframe(df, hide_index=True)
        st.write(f"Check ‖b − Ax‖ = {np.linalg.norm(b - A @ x):.2e} (should be ≈ 0)")
else:
    st.caption("Enter your values, then press **Calculate**.")
