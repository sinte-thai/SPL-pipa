import streamlit as st
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd

st.set_page_config(
    page_title="Dashboard SPL Pipa Air 4x4 - Aljabar Matriks",
    page_icon="💧",
    layout="wide",
)

st.title("💧 Dashboard Solusi SPL Jaringan Pipa Air (Matriks 4×4)")
st.caption("Portofolio Aljabar Matriks — Topik 2: Arus Aliran Air di Saluran/Pipa | Semester Gasal 2026/2027")

# Matriks koefisien tetap 4x4
# Konvensi: b_i = debit bersih keluar dari simpul i (positif = sumber/masuk dari luar)
# x1 = B→C, x2 = A→C, x3 = A→B, x4 = A→D
A = np.array([
    [0.0,  1.0,  1.0,  1.0],  # Simpul A: x2 + x3 + x4 = b1
    [1.0,  0.0, -1.0,  0.0],  # Simpul B: x1 - x3 = b2
    [-1.0, -1.0, 0.0,  0.0],  # Simpul C: -x1 - x2 = b3
    [0.0,  0.0,  0.0, -1.0],  # Simpul D: -x4 = b4
])

with st.sidebar:
    st.header("⚙️ Parameter Masukan/Keluaran Simpul (L/s)")
    st.markdown("Nilai positif (`+`) = air masuk dari luar, negatif (`-`) = air keluar ke zona.")
    b1 = st.number_input("Simpul A (b₁)", value=100.0, step=5.0)
    b2 = st.number_input("Simpul B (b₂)", value=-20.0, step=5.0)
    b3 = st.number_input("Simpul C (b₃)", value=-50.0, step=5.0)
    b4 = st.number_input("Simpul D (b₄)", value=-30.0, step=5.0)
    b = np.array([b1, b2, b3, b4])

    st.divider()
    st.subheader("🔄 Parameter Ruang Null (t)")
    t_val = st.slider(
        "Debit sirkulasi loop A→B→C→A (t, L/s)",
        min_value=-50.0, max_value=150.0, value=30.0, step=1.0,
    )

rank_A = int(np.linalg.matrix_rank(A))
rank_Ab = int(np.linalg.matrix_rank(np.column_stack([A, b])))
is_consistent = (rank_A == rank_Ab)
A_pinv = np.linalg.pinv(A)
x_min = A_pinv @ b

col_left, col_right = st.columns([1.15, 1.0])

with col_left:
    st.subheader("1. Skema Jaringan Pipa & Status Konsistensi")

    if is_consistent:
        st.success(
            f"✅ SPL **KONSISTEN** (rank(A) = rank[A|b] = {rank_A}, "
            f"Σbᵢ = {np.sum(b):.2f})."
        )
        # Solusi partikular dengan x3 = 0
        x_p = np.array([b2, -b2 - b3, 0.0, -b4])
        v_null = np.array([1.0, -1.0, 1.0, 0.0])
        x_curr = x_p + t_val * v_null

        # Syarat xᵢ ≥ 0:
        # x1 = b2 + t ≥ 0  → t ≥ -b2
        # x2 = -b2-b3-t ≥ 0 → t ≤ -b2-b3
        # x3 = t ≥ 0
        # x4 = -b4 ≥ 0 (tidak bergantung t)
        t_min = max(-b2, 0.0)
        t_max = -b2 - b3
        x4_ok = (-b4 >= 0)
    else:
        st.error(
            f"❌ SPL **TIDAK KONSISTEN** (rank(A) = {rank_A} ≠ rank[A|b] = {rank_Ab}, "
            f"Σbᵢ = {np.sum(b):.2f} ≠ 0). Menampilkan solusi kuadrat terkecil norma minimum."
        )
        x_curr = x_min.copy()

    # Gambar jaringan pipa
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.set_xlim(-0.8, 5.2)
    ax.set_ylim(-0.7, 3.3)
    ax.axis("off")

    nodes = {"A": (1.2, 2.2), "B": (0.4, 0.4), "C": (2.6, 0.4), "D": (3.8, 2.2)}
    pipes = [
        ("B", "C", f"x₁ = {x_curr[0]:.1f} L/s", (0, -0.32), "#1d4ed8"),
        ("A", "C", f"x₂ = {x_curr[1]:.1f} L/s", (0.48, 0.10), "#1d4ed8"),
        ("A", "B", f"x₃ = {x_curr[2]:.1f} L/s", (-0.52, 0.10), "#1d4ed8"),
        ("A", "D", f"x₄ = {x_curr[3]:.1f} L/s", (0, 0.32), "#0f766e"),
    ]
    for u, v, lbl, off, col in pipes:
        p1, p2 = nodes[u], nodes[v]
        ax.annotate(
            "", xy=p2, xytext=p1,
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.65,head_width=0.35",
                color=col, lw=2.3, shrinkA=20, shrinkB=20,
            ),
        )
        mx = (p1[0] + p2[0]) / 2 + off[0]
        my = (p1[1] + p2[1]) / 2 + off[1]
        ax.text(
            mx, my, lbl, ha="center", va="center", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#93c5fd"),
        )

    for name, (x, y) in nodes.items():
        ax.add_patch(patches.Circle((x, y), 0.25, fc="#1e293b", ec="#0f172a", zorder=5))
        ax.text(x, y, name, ha="center", va="center", color="white",
                fontsize=11, fontweight="bold", zorder=6)

    ax.text(1.2, 2.85, f"b₁ = {b1:+.1f} L/s", ha="center", fontsize=9,
            fontweight="bold", color="#065f46")
    ax.text(0.4, -0.35, f"b₂ = {b2:+.1f} L/s", ha="center", fontsize=9,
            fontweight="bold", color="#991b1b")
    ax.text(2.6, -0.35, f"b₃ = {b3:+.1f} L/s", ha="center", fontsize=9,
            fontweight="bold", color="#991b1b")
    ax.text(4.45, 2.2, f"b₄ = {b4:+.1f} L/s", ha="left", va="center", fontsize=9,
            fontweight="bold", color="#991b1b")
    st.pyplot(fig)
    plt.close(fig)

with col_right:
    st.subheader("2. Ringkasan Debit Pipa & Norma")
    df_flow = pd.DataFrame({
        "Pipa": ["x₁ (B → C)", "x₂ (A → C)", "x₃ (A → B)", "x₄ (A → D)"],
        "Debit Saat Ini (L/s)": np.round(x_curr, 4),
        "Status Arah": [
            "Searah (≥ 0)" if val >= -1e-9 else "Berbalik (< 0)" for val in x_curr
        ],
    })
    st.dataframe(df_flow, hide_index=True)

    st.metric("Norma Euclidean Saat Ini ||x||₂", f"{np.linalg.norm(x_curr):.4f} L/s")
    st.metric("Norma Minimum ||x_min||₂ (via A⁺b)", f"{np.linalg.norm(x_min):.4f} L/s")

    if is_consistent:
        if t_min <= t_max and x4_ok:
            st.info(
                f"Rentang t yang membuat semua debit non-negatif: "
                f"**{t_min:.1f} ≤ t ≤ {t_max:.1f} L/s**"
            )
        elif not x4_ok:
            st.warning(
                "Tidak ada t yang valid: x₄ = -b₄ bernilai negatif, "
                "sehingga pipa 4 harus berbalik arah."
            )
        else:
            st.warning("Tidak ada nilai t yang membuat seluruh debit non-negatif untuk konfigurasi b ini.")

st.divider()
st.subheader("3. Eksplorasi 7 Konsep Aljabar Matriks")

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "1. Dependensi Linier",
    "2. Ruang Null & Solusi",
    "3. Ortogonalitas & Norma Min",
    "4. Kuadrat Terkecil & Residual",
    "5. Eigen & Diagonalisasi",
    "6. Transformasi Linier",
    "7. LU, SVD & Sparsitas",
])

with tab1:
    st.markdown("**Matriks Koefisien $A$ (4×4):**")
    st.dataframe(
        pd.DataFrame(A, columns=["x₁", "x₂", "x₃", "x₄"],
                     index=["Simpul A", "Simpul B", "Simpul C", "Simpul D"]),
    )
    st.markdown(f"- **Rank($A$)** = `{rank_A}`, **Dimensi Ruang Kolom** = `{rank_A}`")
    st.markdown(r"- **Relasi Kolom**: $c_1 - c_2 + c_3 = 0$ (kolom bergantung linier karena membentuk loop segitiga A–B–C).")
    st.markdown(r"- **Basis Ruang Kolom**: $\{c_1, c_2, c_4\}$.")

with tab2:
    st.markdown(r"- **Syarat Konsistensi**: $\text{rank}[A\mid b] = \text{rank}(A) = 3 \iff b_1 + b_2 + b_3 + b_4 = 0$.")
    st.markdown(r"- **Basis Ruang Null**: $v = [1, -1, 1, 0]^T$, $\dim(N(A)) = 1$.")
    if is_consistent:
        st.markdown(
            f"- **Solusi Umum**: $x = [{b2:.1f},\\ {-b2-b3:.1f},\\ 0,\\ {-b4:.1f}]^T + t[1, -1, 1, 0]^T$."
        )

with tab3:
    st.markdown(r"- Vektor yang tegak lurus terhadap setiap baris $A$ adalah vektor di $N(A)$: $v = [1, -1, 1, 0]^T$.")
    st.markdown(
        f"- **Solusi Norma Minimum** ($x_{{\\min}} = A^+ b$): "
        f"`{np.round(x_min, 4).tolist()}` dengan $\\|x_{{\\min}}\\|_2 = {np.linalg.norm(x_min):.4f}$."
    )

with tab4:
    st.markdown("Simulasi perubahan satu data menjadi tidak konsisten (misal $b_4' = b_4 + 4$):")
    b_inc = b.copy()
    b_inc[3] += 4.0
    x_ls = A_pinv @ b_inc
    r_vec = b_inc - A @ x_ls
    c1, c2, c3 = st.columns(3)
    c1.write("**Vektor b' Tak Konsisten:**")
    c1.write(np.round(b_inc, 4))
    c2.write("**Solusi Kuadrat Terkecil x̂:**")
    c2.write(np.round(x_ls, 4))
    c3.write(f"**Residual r (‖r‖₂ = {np.linalg.norm(r_vec):.4f}):**")
    c3.write(np.round(r_vec, 4))
    st.markdown(f"Verifikasi ortogonalitas $A^T r$ (harus ≈ 0): `{np.round(A.T @ r_vec, 8).tolist()}`")

with tab5:
    eigvals, eigvecs = np.linalg.eig(A)
    st.markdown("**Nilai Eigen ($\\lambda$):**")
    st.code(np.array2string(np.round(eigvals, 4)))
    st.markdown("**Matriks Vektor Eigen ($P$):**")
    st.code(np.array2string(np.round(eigvecs, 4)))
    st.markdown(
        "Nilai eigen 0 muncul karena $\\det(A) = 0$ (rank 3 < 4), "
        "sehingga $A$ tidak bisa dibalik."
    )

with tab6:
    st.markdown(f"Pemetaan $T(x) = Ax$ untuk vektor input $x = {np.round(x_curr, 2).tolist()}$:")
    st.write("**Hasil $Ax$:**", np.round(A @ x_curr, 4).tolist())
    st.markdown(
        f"**Teorema Rank-Nullity**: rank(T) + nullity(T) = {rank_A} + {4 - rank_A} = 4 = dim(ℝ⁴)."
    )

with tab7:
    P_lu, L_lu, U_lu = la.lu(A)
    _, S_svd, _ = np.linalg.svd(A)
    lu_ok = np.allclose(P_lu @ L_lu @ U_lu, A)
    nnz = int(np.count_nonzero(A))
    zeros = A.size - nnz
    sparsity = zeros / A.size * 100

    st.markdown(r"**Dekomposisi $A = PLU$** (SciPy mengembalikan $P, L, U$ sehingga $A = P L U$):")
    st.markdown(f"Verifikasi $PLU = A$: **{lu_ok}**")
    cl, cu = st.columns(2)
    cl.write("Matriks L:")
    cl.dataframe(pd.DataFrame(np.round(L_lu, 4)))
    cu.write("Matriks U:")
    cu.dataframe(pd.DataFrame(np.round(U_lu, 4)))
    st.markdown(f"**Nilai Singular ($\\sigma_i$):** `{np.round(S_svd, 4).tolist()}`")
    st.markdown(
        f"**Sparsitas Matriks $A$**: {zeros} dari {A.size} elemen bernilai nol "
        f"(**{sparsity:.1f}%**)."
    )
