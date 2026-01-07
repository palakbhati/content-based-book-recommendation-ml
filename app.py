import streamlit as st
import pandas as pd
import pickle

# loading files
df = pickle.load(open("books_df.pkl", "rb"))
cosine_sim = pickle.load(open("cosine_sim.pkl", "rb"))

# function
def recommend_books(book_query, top_n=5):
    book_query = book_query.lower().strip()

    # Partial match search
    matches = df[df['Book Name'].str.contains(book_query, regex=False)]

    if matches.empty:
        return None, None

    selected_idx = matches.index[0]
    selected_book = df.loc[selected_idx]

    sim_scores = list(enumerate(cosine_sim[selected_idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    sim_scores = sim_scores[1:top_n+1]
    similar_indices = [i[0] for i in sim_scores]

    similar_books = df.iloc[similar_indices]

    return selected_book, similar_books


# streamlit UI
st.set_page_config(page_title="Book Recommendation System", layout="wide")

st.title("📚 Book Recommendation System")
st.write("Content-Based Recommendation using TF-IDF")

user_input = st.text_input("Enter book name")

if st.button("Recommend"):
    book, recs = recommend_books(user_input)

    if book is None:
        st.warning("❌ Book not found. Please try another name.")
    else:
        st.subheader("📖 Selected Book")
        st.write(f"**Book Name:** {book['Book Name'].title()}")
        st.write(f"**Author:** {book['Author']}")
        st.write(f"**Publisher:** {book['Publisher Name']}")
        st.write(f"**Category:** {book['Category']}")
        st.write(f"**Price:** ₹{book['Price']}")

        st.subheader("🔍 Similar Books")
        st.dataframe(
            recs[['Book Name', 'Author', 'Category', 'Price']]
            .reset_index(drop=True)
        )
