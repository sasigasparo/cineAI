"""
Generate sample MovieLens-style data for development/testing.
In production, download the real dataset from:
https://grouplens.org/datasets/movielens/
"""
import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

MOVIES = [
    (1, "Toy Story (1995)", "Animation|Children|Comedy"),
    (2, "Jumanji (1995)", "Adventure|Children|Fantasy"),
    (3, "Grumpier Old Men (1995)", "Comedy|Romance"),
    (296, "Pulp Fiction (1994)", "Comedy|Crime|Drama|Thriller"),
    (318, "Shawshank Redemption, The (1994)", "Crime|Drama"),
    (356, "Forrest Gump (1994)", "Comedy|Drama|Romance|War"),
    (480, "Jurassic Park (1993)", "Action|Adventure|Sci-Fi|Thriller"),
    (527, "Schindler's List (1993)", "Drama|War"),
    (589, "Terminator 2: Judgment Day (1991)", "Action|Sci-Fi"),
    (593, "Silence of the Lambs, The (1991)", "Crime|Horror|Thriller"),
    (858, "Godfather, The (1972)", "Crime|Drama"),
    (1196, "Star Wars: Episode V (1980)", "Action|Adventure|Sci-Fi"),
    (1210, "Star Wars: Episode VI (1983)", "Action|Adventure|Sci-Fi"),
    (1270, "Back to the Future (1985)", "Adventure|Comedy|Sci-Fi"),
    (1580, "Men in Black (1997)", "Action|Comedy|Sci-Fi"),
    (1721, "Titanic (1997)", "Drama|Romance"),
    (2028, "Saving Private Ryan (1998)", "Action|Drama|War"),
    (2571, "Matrix, The (1999)", "Action|Sci-Fi|Thriller"),
    (2858, "American Beauty (1999)", "Drama|Romance"),
    (3578, "Gladiator (2000)", "Action|Adventure|Drama"),
    (4226, "Memento (2000)", "Mystery|Thriller"),
    (4993, "Lord of the Rings: Fellowship (2001)", "Adventure|Fantasy"),
    (5952, "Lord of the Rings: Two Towers (2002)", "Adventure|Fantasy"),
    (7153, "Lord of the Rings: Return (2003)", "Adventure|Fantasy"),
    (8961, "Incredibles, The (2004)", "Action|Adventure|Animation|Children"),
    (33794, "Batman Begins (2005)", "Action|Crime|Thriller"),
    (58559, "Dark Knight, The (2008)", "Action|Crime|Drama|Thriller"),
    (68954, "Inception (2010)", "Action|Crime|Drama|Mystery|Sci-Fi|Thriller"),
    (79132, "Inception (2010)", "Action|Sci-Fi|Thriller"),
    (91529, "Dark Knight Rises, The (2012)", "Action|Adventure|Crime|Drama"),
    (96079, "Interstellar (2014)", "Sci-Fi|Drama"),
    (112852, "Guardians of the Galaxy (2014)", "Action|Adventure|Sci-Fi"),
    (122882, "Mad Max: Fury Road (2015)", "Action|Adventure|Sci-Fi|Thriller"),
    (131724, "The Revenant (2015)", "Action|Adventure|Drama|Western"),
    (134130, "La La Land (2016)", "Comedy|Drama|Musical|Romance"),
]

movies_df = pd.DataFrame(MOVIES, columns=["movieId", "title", "genres"])
movies_df.to_csv("movies.csv", index=False)
print(f"Saved {len(movies_df)} movies")

# Generate ratings
n_users = 300
user_ids = list(range(1, n_users + 1))
movie_ids = movies_df["movieId"].tolist()

rows = []
for user_id in user_ids:
    n_ratings = random.randint(10, 30)
    rated_movies = random.sample(movie_ids, min(n_ratings, len(movie_ids)))
    for movie_id in rated_movies:
        rating = round(random.gauss(3.5, 1.0), 1)
        rating = max(0.5, min(5.0, rating))
        rating = round(rating * 2) / 2
        timestamp = random.randint(1000000000, 1700000000)
        rows.append((user_id, movie_id, rating, timestamp))

ratings_df = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
ratings_df.to_csv("ratings.csv", index=False)
print(f"Saved {len(ratings_df)} ratings from {n_users} users")
