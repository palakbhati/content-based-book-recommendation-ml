import streamlit as st
import pandas as pd
import pickle
from rapidfuzz import process, fuzz

# ---------------- LOAD DATA ---------------- #
@st.cache_data
def load_data():
    df = pickle.load(open("books_df.pkl", "rb"))
    cosine_sim = pickle.load(open("cosine_sim.pkl", "rb"))
    return df, cosine_sim

df, cosine_sim = load_data()

# Lowercase book names for matching
df["book_name_lower"] = df["Book Name"].str.lower()

# ---------------- SEARCH SUGGESTIONS ---------------- #
def get_suggestions(query, limit=10):
    if not query:
        return []

    choices = df["Book Name"].tolist()
    results = process.extract(
        query,
        choices,
        scorer=fuzz.WRatio,
        limit=limit
    )
    return [r[0] for r in results if r[1] > 60]


# ---------------- RECOMMEND FUNCTION ---------------- #
def recommend_books(book_name, top_n=5):
    book_name = book_name.lower().strip()

    matches = df[df["book_name_lower"] == book_name]

    if matches.empty:
        return None, None

    idx = matches.index[0]
    selected_book = df.loc[idx]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    sim_scores = sim_scores[1:top_n+1]
    book_indices = [i[0] for i in sim_scores]

    similar_books = df.iloc[book_indices]

    return selected_book, similar_books


# ---------------- STREAMLIT UI ---------------- #
st.set_page_config(page_title="Book Recommendation System", layout="wide")

st.title("📚 Book Recommendation System")
st.write("Smart content-based book recommendation")

# User typing input
query = st.text_input("🔍 Search book name")

suggestions = get_suggestions(query)

selected_book_name = st.selectbox(
    "Suggestions",
    options=suggestions,
    index=None,
    placeholder="Start typing to see suggestions"
)

# Recommend button
if st.button("Recommend"):

    if not selected_book_name:
        st.warning("❌ Please select a book from suggestions.")
    else:
        book, recs = recommend_books(selected_book_name)

        if book is None:
            st.error("Book not found.")
        else:
            st.subheader("📖 Selected Book")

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
