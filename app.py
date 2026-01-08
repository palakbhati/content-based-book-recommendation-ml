import streamlit as st
import pandas as pd
import pickle

# ---------------- LOAD DATA ---------------- #
@st.cache_data
def load_data():
    df = pickle.load(open("books_df.pkl", "rb"))
    cosine_sim = pickle.load(open("cosine_sim.pkl", "rb"))
    return df, cosine_sim

df, cosine_sim = load_data()

df["Book Name"] = df["Book Name"].astype(str)

# ---------------- RECOMMEND FUNCTION ---------------- #
def recommend_books(book_name, top_n=5):

    matches = df[df["Book Name"] == book_name]

    if matches.empty:
        return None, None

    idx = matches.index[0]
    selected_book = df.loc[idx]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    sim_scores = sim_scores[1:top_n+1]
    indices = [i[0] for i in sim_scores]

    similar_books = df.iloc[indices]

    return selected_book, similar_books


# ---------------- STREAMLIT UI ---------------- #
st.set_page_config(page_title="Book Recommendation System", layout="wide")

st.title("📚 Book Recommendation System")
st.write("Start typing a book name to get suggestions")

# 🔍 SINGLE SEARCHABLE DROPDOWN
selected_book_name = st.selectbox(
    "Search book",
    options=df["Book Name"].unique(),
    index=None,
    placeholder="Type to search books..."
)

if selected_book_name:
    book, recs = recommend_books(selected_book_name)

    if book is None:
        st.warning("Book not found")
    else:
        st.subheader("📖 Selected Book Details")

        col1, col2 = st.columns(2)

        with col1:
            st.write(f"**Book Name:** {book['Book Name']}")
            st.write(f"**Author:** {book['Author']}")
            st.write(f"**Publisher:** {book['Publisher Name']}")
            st.write(f"**Category:** {book['Category']}")

        with col2:
            st.write(f"**Price:** ₹{book['Price']}")
            st.write(f"**Discount:** {book['Discount %']}%")
            st.write(f"**Delivery Charge:** ₹{book['Delivery Charge']}")

        st.subheader("🔁 Similar Books")

        st.dataframe(
            recs[['Book Name', 'Author', 'Category', 'Price']]
            .reset_index(drop=True),
            use_container_width=True
        )
