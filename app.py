
import streamlit as st
import numpy as np
import pandas as pd
import sympy as sp

st.set_page_config(
    page_title="Mini PageRank | Group 9",
    page_icon="🌐",
    layout="wide"
)

# ---------------- HOME ----------------

st.title("🌐 MINI PAGERANK")
st.subheader("Ranking Web Pages with Eigenvectors")
st.caption("Linear Algebra Project | Group 9")

st.markdown("""
Welcome to our Mini PageRank project.

This application demonstrates how matrices, eigenvectors,
eigenvalues and linear algebra are used to rank web pages.
""")

st.divider()
st.header("Project Team")

members = [
    ("Tahreem Ajmal", "BSSE-GIU-SP26-021"),
    ("Ans Farooq", "BSSE-GIU-SP26-006"),
    ("Muhammad Zain Abbas", "BSSE-GIU-SP26-014"),
    ("Wajid Hussain", "BSSE-GIU-SP26-022")
]

cols = st.columns(4)

for col, member in zip(cols, members):
    with col:
        st.markdown(f"**{member[0]}**")
        st.caption(member[1])

cols = st.columns(4)

for col, member in zip(cols, members):
    with col:
        st.markdown(f"**{member[0]}**")
        st.caption(member[1])
cols = st.columns(4)

for col, member in zip(cols, members):
    col.info(member)


# ---------------- TABS ----------------

tab1, tab2, tab3 = st.tabs([
    "PageRank Calculator",
    "Mathematical Working",
    "Special Cases"
])


# ==================================================
# TAB 1: PAGERANK CALCULATOR
# ==================================================

with tab1:

    st.header("1. Input Adjacency Matrix")

    st.write(
        "Enter 1 if a page links to another page, "
        "otherwise enter 0."
    )

    default_matrix = pd.DataFrame(
        [[0, 1, 1],
         [0, 0, 1],
         [1, 0, 0]],
        index=["Page A", "Page B", "Page C"],
        columns=["Page A", "Page B", "Page C"]
    )

    matrix_df = st.data_editor(
        default_matrix,
        num_rows="fixed",
        use_container_width=True,
        key="adjacency_editor"
    )

    if st.button("Calculate PageRank", type="primary"):

        try:
            A = matrix_df.to_numpy(dtype=float)

            if not np.all(np.isfinite(A)):
                st.error("Enter valid numbers.")
                st.stop()

            if np.any(A < 0):
                st.error("Negative links are not allowed.")
                st.stop()

            if not np.all(np.isin(A, [0, 1])):
                st.error("Enter only 0 or 1 in the adjacency matrix.")
                st.stop()

            n = len(A)
            outgoing = A.sum(axis=1)

            # Transition Matrix
            P = np.zeros((n, n))

            for j in range(n):
                if outgoing[j] == 0:
                    P[:, j] = 1 / n
                else:
                    P[:, j] = A[j, :] / outgoing[j]

            # Google Matrix
            d = 0.85

            G = (
                d * P
                + (1 - d) / n * np.ones((n, n))
            )

            # Power Iteration
            rank = np.ones(n) / n
            history = []

            for iteration in range(1000):

                new_rank = G @ rank
                history.append(new_rank.copy())

                difference = np.linalg.norm(
                    new_rank - rank, 1
                )

                rank = new_rank

                if difference < 1e-10:
                    break

            # NumPy Eigenvector Verification
            values, vectors = np.linalg.eig(G)

            index = np.argmin(np.abs(values - 1))

            eigenvector = np.real(vectors[:, index])

            if eigenvector.sum() < 0:
                eigenvector = -eigenvector

            eigenvector = eigenvector / eigenvector.sum()

            verification = np.linalg.norm(
                rank - eigenvector
            )

            # SymPy Verification
            G_sym = sp.Matrix(G.tolist())
            rank_sym = sp.Matrix(rank.tolist())

            sympy_residual = (
                G_sym * rank_sym - rank_sym
            ).norm()

            # Save results
            st.session_state["pagerank_data"] = {
                "A": A,
                "P": P,
                "G": G,
                "rank": rank,
                "history": history,
                "values": values,
                "eigenvector": eigenvector,
                "verification": verification,
                "sympy_residual": float(sympy_residual),
                "names": list(matrix_df.index)
            }

        except Exception as e:
            st.error(f"Calculation Error: {e}")

    # Display saved results
    data = st.session_state.get("pagerank_data")

    if data is not None:

        A = data["A"]
        P = data["P"]
        G = data["G"]
        rank = data["rank"]
        history = data["history"]
        names = data["names"]

        st.divider()
        st.header("2. Matrix Calculations")

        st.subheader("Adjacency Matrix")
        st.dataframe(A)

        st.subheader("Transition Matrix")
        st.dataframe(P)

        st.subheader("Google Matrix")
        st.dataframe(G)

        st.divider()
        st.header("3. Final PageRank Results")

        results = pd.DataFrame({
            "Web Page": names,
            "PageRank Score": rank,
            "Percentage": rank * 100
        })

        results = results.sort_values(
            "PageRank Score",
            ascending=False
        )

        st.dataframe(
            results,
            use_container_width=True
        )

        st.bar_chart(
            results.set_index("Web Page")[
                "PageRank Score"
            ]
        )

        st.success(
            f"Total PageRank Score: {rank.sum():.6f}"
        )

        st.divider()
        st.header("4. Iteration History")

        history_df = pd.DataFrame(
            history,
            columns=names
        )

        history_df.index = range(
            1, len(history_df) + 1
        )

        st.write("Total Iterations:", len(history))

        st.dataframe(
            history_df,
            use_container_width=True
        )

        st.divider()
        st.header("5. Eigenvector Verification")

        st.write("Eigenvalues:")

        st.dataframe(
            pd.DataFrame({
                "Eigenvalue": [
                    str(v) for v in data["values"]
                ]
            }),
            use_container_width=True
        )

        st.write("Eigenvector PageRank:")

        st.dataframe(
            pd.DataFrame({
                "Web Page": names,
                "Eigenvector Score": data["eigenvector"]
            }),
            use_container_width=True
        )

        st.metric(
            "NumPy Verification Difference",
            f"{data['verification']:.12f}"
        )

        st.metric(
            "SymPy Verification Residual",
            f"{data['sympy_residual']:.12f}"
        )

        if (
            data["verification"] < 1e-8
            and data["sympy_residual"] < 1e-8
        ):
            st.success(
                "Our algorithm is successfully verified "
                "using NumPy and SymPy!"
            )
        else:
            st.warning(
                "Please check the numerical results."
            )


# ==================================================
# TAB 2: MATHEMATICAL WORKING
# ==================================================

with tab2:

    st.header("6. Step-by-Step Mathematical Working")

    data = st.session_state.get("pagerank_data")

    if data is None:

        st.info(
            "First calculate PageRank in the "
            "PageRank Calculator tab."
        )

    else:

        G = data["G"]

        st.subheader("Step 1: Google Matrix")

        st.write(
            "The Google Matrix is calculated using:"
        )

        st.latex(
            r"G = dP + \frac{1-d}{n}J"
        )

        st.dataframe(G)

        st.subheader("Step 2: Eigenvector Equation")

        st.write(
            "For PageRank, we solve the eigenvector "
            "equation for eigenvalue 1."
        )

        st.latex(
            r"(G-I)x=0"
        )

        M = sp.Matrix(
            np.round(G - np.eye(len(G)), 8).tolist()
        )

        st.write("Matrix G - I:")

        st.code(str(M))

        st.subheader("Step 3: Row Operations")

        rref_matrix, pivot_columns = M.rref()

        st.write("Reduced Row Echelon Form (RREF):")

        st.code(str(rref_matrix))

        st.write(
            "Pivot column positions:",
            [p + 1 for p in pivot_columns]
        )

        st.write(
            "The RREF helps us identify the "
            "relationships between the eigenvector entries."
        )

        st.subheader("Step 4: Determinant")

        G_sym = sp.Matrix(
            np.round(G, 6).tolist()
        )

        determinant = G_sym.det()

        st.write("Determinant of Google Matrix:")

        st.code(str(determinant.evalf(6)))

        st.subheader("Step 5: Cofactor Matrix")

        cofactor_matrix = G_sym.cofactor_matrix()

        st.write(
            "The cofactor of each entry is calculated "
            "using its corresponding minor and sign."
        )

        st.code(str(cofactor_matrix))

        st.subheader("Step 6: Characteristic Polynomial")

        lam = sp.symbols("lambda")

        characteristic_polynomial = (
            G_sym.charpoly(lam).as_expr()
        )

        st.write(
            "Characteristic polynomial:"
        )

        st.latex(
            sp.latex(characteristic_polynomial)
        )

        st.write(
            "Eigenvalues are obtained by solving:"
        )

        st.latex(
            r"\det(G-\lambda I)=0"
        )


# ==================================================
# TAB 3: SPECIAL CASES
# ==================================================

with tab3:

    st.header("7. Special Cases in Linear Algebra")

    st.write(
        "These examples demonstrate important "
        "special cases in matrix algebra."
    )

    # Singular Matrix
    st.subheader("Case 1: Singular Matrix")

    singular = sp.Matrix([
        [1, 2],
        [2, 4]
    ])

    st.write("Example Matrix:")

    st.code(str(singular))

    st.write(
        "Determinant:",
        singular.det()
    )

    st.write(
        "Rank:",
        singular.rank()
    )

    if singular.det() == 0:
        st.warning(
            "This matrix is singular because "
            "its determinant is zero."
        )

    # Inconsistent System
    st.divider()
    st.subheader("Case 2: Inconsistent System")

    st.write("Consider the system:")

    st.latex(r"x+y=2")
    st.latex(r"2x+2y=5")

    augmented = sp.Matrix([
        [1, 1, 2],
        [2, 2, 5]
    ])

    st.write("Augmented Matrix:")

    st.code(str(augmented))

    rref_augmented, pivots = augmented.rref()

    st.write("RREF:")

    st.code(str(rref_augmented))

    st.error(
        "The last row represents 0 = 1. "
        "Therefore, this system is inconsistent "
        "and has no solution."
    )

    # Non-Diagonalizable Matrix
    st.divider()
    st.subheader("Case 3: Non-Diagonalizable Matrix")

    non_diagonal = sp.Matrix([
        [2, 1],
        [0, 2]
    ])

    st.write("Example Matrix:")

    st.code(str(non_diagonal))

    lam = sp.symbols("lambda")

    char_poly = non_diagonal.charpoly(lam).as_expr()

    st.write("Characteristic Polynomial:")

    st.latex(sp.latex(char_poly))

    st.write("Eigenvalues:")

    st.write(non_diagonal.eigenvals())

    st.write(
        "Is this matrix diagonalizable?",
        non_diagonal.is_diagonalizable()
    )

    st.write(
        "The eigenvalue 2 has algebraic multiplicity 2, "
        "but its eigenspace has dimension 1."
    )

    st.warning(
        "This matrix is not diagonalizable because "
        "it does not have enough linearly independent "
        "eigenvectors."
    )


# ---------------- ABOUT PROJECT ----------------

st.divider()

st.header("About This Project")

st.write("""
PageRank measures the importance of web pages
based on their incoming links.

This project demonstrates the use of:

- Adjacency and transition matrices
- Google Matrix
- Power Iteration
- Eigenvalues and eigenvectors
- Row operations and determinants
- Characteristic polynomials
- Matrix verification
- Special cases in linear algebra
""")

st.caption(
    "Developed by Group 9 | Linear Algebra Project"
)
