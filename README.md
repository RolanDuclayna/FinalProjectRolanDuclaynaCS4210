# Hybrid Movie and Video-Game Recommendation System

This project is a hybrid two-tower recommendation system with separate movie and video-game recommenders. The application never retrains a model when a user requests recommendations. It loads precomputed item embeddings and metadata, then creates a temporary user representation from the user’s selected favorites.

## How to run

1. Install the required packages listed below.
2. Run `MovieRecommendationModel.ipynb` from top to bottom. It downloads MovieLens data, trains the movie model, evaluates it, and saves:

   ```text
   best_movie_model.pth
   movie_item_embeddings.pt
   movie_embedding_table.csv
   ```

3. Run `GameRecommendationModel.ipynb` from top to bottom. It downloads the Steam data, trains the game model, evaluates it, and saves:

   ```text
   best_game_model.pth
   game_item_embeddings.pt
   game_embedding_table.csv
   ```

4. Place the six saved files in the same folder as `RecommendationApp.ipynb`.
5. Run `RecommendationApp.ipynb` from top to bottom. Its final cell starts the command-line-style notebook application.
6. Choose `movies` or `games`, enter favorite titles, select numbered matches when prompted, and type `stop` when finished. Type `exit` to close the application.

The current uploaded copies may have version suffixes such as `(3)` or `(4)`. Use the latest movie, game, and application notebook copies, or rename them to the names above.

## Required packages

Install these packages in the Python environment used by the Jupyter kernel:

```bash
python -m pip install pandas numpy requests scikit-learn matplotlib torch jupyter ipykernel
```

Built-in Python modules such as `ast`, `gzip`, `io`, `pathlib`, `re`, and `difflib` do not require separate installation.

## Main code locations

- `MovieRecommendationModel.ipynb`: MovieLens loading, cleaning, positive/negative interaction creation, TF-IDF features, movie two-tower training, best-epoch selection, evaluation, and movie embedding generation.
- `GameRecommendationModel.ipynb`: Steam loading, cleaning, positive/negative interaction creation, TF-IDF features, game two-tower training, best-epoch selection, evaluation, and game embedding generation.
- `RecommendationApp.ipynb`: Saved-file loading, fuzzy title matching, numbered title selection, favorite-item collection, domain-specific recommendation selection, and the repeating movie/game application loop.

## Notes

The application uses the saved `.pt` embedding files and `.csv` metadata tables at runtime. The `.pth` checkpoints are retained for model reproducibility and future retraining, but the application does not need to retrain either model.

Before final submission, remove the redundant title-selection cells from the game training notebook and keep the title-selection/application code in `RecommendationApp.ipynb`. Also keep only one game embedding-generation/save block so the game notebook does not recompute the same embeddings twice.
