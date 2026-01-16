
import pandas as pd;
from scipy import sparse 
from sklearn.metrics.pairwise import cosine_similarity 

ratings = pd.read_csv('toy_dataset.csv', index_col=0)
# replacing Nan values with zero
ratings = ratings.fillna(0)
# print(ratings)

# standardizing each row 
def standardize(row): 
    new_row = (row - row.mean()) / (row.max() - row.min())
    return new_row

ratings_std = ratings.apply(standardize)
print(ratings_std)

# TRANSPOSE IS NEEDED BELOW B/C I AM DOING ITEM TO ITEM CF
# we are taking a transpose since we want similarity btw items which need to be in rows 
item_similarity = cosine_similarity(ratings_std.T) 
print(item_similarity)

# Converting to a dataframe 

item_similarity_df = pd.DataFrame(item_similarity, index=ratings.columns, columns =ratings.columns)
print(item_similarity_df)

# Lets Make Recommendations 

def get_similar_movies(movie_name, user_rating):
    similar_score = item_similarity_df[movie_name]*(user_rating-2.5)
    similar_score = similar_score.sort_values(ascending=False)

    return similar_score

print(get_similar_movies('action1', 5))
print(get_similar_movies('romantic3', 1))

# if user has rated multiple movies 

action_lover = [('action1', 5), ('romantic2', 1), ('romantic3', 1)]
similar_movies = pd.DataFrame()

frames = []

for movie, rating in action_lover:
    frames.append(get_similar_movies(movie, rating))

    similar_movies = pd.concat(frames, axis=1)

# testing it out on a real dataframe 

ratings1 = pd.read_csv('ratings.csv')
movies = pd.read_csv('movies.csv')
ratings1 =pd.merge(movies, ratings1).drop(['genres', 'timestamp'], axis=1)
print(ratings1)

# creating a pivot table user matrix

user_ratings = ratings1.pivot_table(index=['userId'], columns = ['title'], values= 'rating')
print(user_ratings.head())

# removing noise from the dataset 

# let's remove movies which have less than 10 users who rated it and fill the remaining with 0
user_ratings = user_ratings.dropna(thresh=10, axis =1).fillna(0)
print(user_ratings)

# let's build our similarity matrix 
item_similarity_df = user_ratings.corr(method='pearson')
print(item_similarity_df.head(50))

def get_similar_movies(movie_name, user_rating):
    similar_score = item_similarity_df[movie_name]*(user_rating-2.5)
    similar_score = similar_score.sort_values(ascending=False)

    return similar_score

action_lover = [('21 Grams (2003)', 2), ('2010: The Year We Make Contact (1984)', 1), ('30 Days of Night (2007)', 4)]


frames = []

for movie, rating in action_lover:
    frames.append(get_similar_movies(movie, rating))

    similar_movies = pd.concat(frames, axis=1)

    print(similar_movies)
