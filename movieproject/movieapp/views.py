
import pickle

from django.shortcuts import render
from sklearn.metrics.pairwise import cosine_similarity

# Load saved ML model
with open(r"D:\movie\movie_recommender.pkl", "rb") as file:
    model_data = pickle.load(file)

movies = model_data['movies']
vectors = model_data['vectors']


def home(request):
    recommendations = []
    selected_movie = ""
    error = ""

    if request.method == "POST":
        selected_movie = request.POST.get("movie", "").strip()

        matches = movies.index[
            movies['title'].str.casefold() == selected_movie.casefold()
        ]

        if len(matches) > 0:
            movie_index = matches[0]

            distances = cosine_similarity(
                vectors[movie_index],
                vectors
            ).flatten()

            movie_indices = distances.argsort()[::-1][1:6]

            for index in movie_indices:
                recommendations.append({
                    'title': movies.iloc[index]['title'],
                    'score': round(float(distances[index]) * 100, 2)
                })
        else:
            error = "Movie not found! Please enter a valid movie name."

    return render(request, 'movieapp/home.html', {
        'recommendations': recommendations,
        'selected_movie': selected_movie,
        'error': error
    })
