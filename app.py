import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("Cleaned_Indian_Food_Dataset.csv")

# Ensure correct data types
df['TranslatedIngredients'] = df['TranslatedIngredients'].astype(str)
df['TranslatedInstructions'] = df['TranslatedInstructions'].astype(str)

# TF-IDF Vectorization on TranslatedIngredients
tfidf = TfidfVectorizer(stop_words='english')
ingredient_matrix = tfidf.fit_transform(df['TranslatedIngredients'])

# Recipe Recommendation Function
def recommend_recipes(user_ingredients, num_recommendations=3):
    user_ingredients_str = " ".join(user_ingredients)
    user_vector = tfidf.transform([user_ingredients_str])
    sim_scores = cosine_similarity(user_vector, ingredient_matrix).flatten()
    top_indices = sim_scores.argsort()[-num_recommendations:][::-1]
    return df.iloc[top_indices][['TranslatedRecipeName', 'TranslatedIngredients', 'TranslatedInstructions', 'image-url']]

# Streamlit UI
st.title("🍽️ Recipe Recommendation System")

# User input field
ingredients_input = st.text_area("Enter available ingredients in english(comma-separated):")

if st.button("Get Recipes"):
    if ingredients_input:
        user_ingredients = [ing.strip().lower() for ing in ingredients_input.split(",")]
        recommendations = recommend_recipes(user_ingredients)

        if not recommendations.empty:
            for _, recipe in recommendations.iterrows():
                st.subheader(recipe["TranslatedRecipeName"])
                st.image(recipe["image-url"], caption=recipe["TranslatedRecipeName"], use_column_width=True)
                st.write("**Ingredients:**", recipe["TranslatedIngredients"])
                st.write("**Instructions:**", recipe["TranslatedInstructions"])
        else:
            st.write("❌ No matching recipes found. Try different ingredients.")
