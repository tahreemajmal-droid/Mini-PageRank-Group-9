
import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(
    page_title="Mini PageRank | Group 9",
    page_icon="🌐",
    layout="wide"
)

st.title("🌐 MINI PAGERANK")
st.subheader("Ranking Web Pages with Eigenvectors")
st.caption("Linear Algebra Project | Group 9")

st.markdown("""
Welcome to our Mini PageRank project.

This application ranks web pages using
transition matrices, eigenvectors and the
PageRank algorithm.
""")

st.divider()

st.header("Project Team")

members = [
    "Tahreem Ajmal",
    "Ans Farooq",
    "Wajid Hussain",
    "Zain Abbas"
]

cols = st.columns(4)

for col, member in zip(cols, members):
    col.info(member)

st.divider()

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
    use_container_width=True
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

        n = len(A)
        outgoing = A.sum(axis=1)

        P = np.zeros((n, n))

        for j in range(n):
            if outgoing[j] == 0:
                P[:, j] = 1 / n
            else:
                P[:, j] = A[j, :] / outgoing[j]

        d = 0.85

        G = (
            d * P
            + (1 - d) / n * np.ones((n, n))
        )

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

        st.divider()
        st.header("2. Matrix Calculations")

        st.write("Adjacency Matrix")
        st.dataframe(A)

        st.write("Transition Matrix")
        st.dataframe(P)

        st.write("Google Matrix")
        st.dataframe(G)

        st.divider()
        st.header("3. Final PageRank Results")

        results = pd.DataFrame({
            "Web Page": matrix_df.index,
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

        st.write("Total Iterations:", len(history))

        st.divider()
        st.header("4. Iteration History")

        history_df = pd.DataFrame(
            history,
            columns=list(matrix_df.index)
        )

        history_df.index = range(
            1, len(history_df) + 1
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        st.divider()
        st.header("5. Eigenvector Verification")

        values, vectors = np.linalg.eig(G)

        index = np.argmin(np.abs(values - 1))

        eigenvector = np.real(vectors[:, index])

        if eigenvector.sum() < 0:
            eigenvector = -eigenvector

        eigenvector = (
            eigenvector / eigenvector.sum()
        )

        verification = np.linalg.norm(
            rank - eigenvector
        )

        st.write("Eigenvalues:")
        st.write(values)

        st.write("Eigenvector PageRank:")
        st.write(eigenvector)

        st.metric(
            "Verification Difference",
            f"{verification:.12f}"
        )

        if verification < 1e-8:
            st.success(
                "Our algorithm is successfully verified!"
            )
        else:
            st.warning(
                "Please check the numerical results."
            )

    except Exception as e:
        st.error(f"Calculation Error: {e}")

st.divider()

st.header("About This Project")

st.write("""
PageRank is an algorithm used to measure the
importance of web pages based on their links.

This project demonstrates how linear algebra,
matrices and eigenvectors can be used to rank
web pages.
""")

st.caption("Developed by Group 9 | Linear Algebra Project")
