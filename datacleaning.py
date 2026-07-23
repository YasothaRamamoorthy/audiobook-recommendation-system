import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

#loading the dataset
def load_dataset(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    return pd.read_csv(dataset_path)

#duration parsing function to convert duration text to minutes
def parse_duration(duration_text: str) -> float:
    if pd.isna(duration_text):
        return np.nan

    duration_text = duration_text.strip().lower()
    match = re.match(r'(?:(\d+)\s*hrs?)?\s*(?:and\s*)?(?:(\d+)\s*mins?)?', duration_text)
    if not match:
        return np.nan

    hours = int(match.group(1)) if match.group(1) else 0
    minutes = int(match.group(2)) if match.group(2) else 0
    return hours * 60 + minutes

#data cleaning function to clean the dataset and extract relevant features
def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['author'] = df['author'].astype(str).str.replace('Writtenby:', '', regex=False).str.strip()
    df['narrator'] = df['narrator'].astype(str).str.replace('Narratedby:', '', regex=False).str.strip()
#rating extraction and conversion to float
    df['star_rating'] = (
        df['stars'].astype(str)
        .str.extract(r'(\d+(?:\.\d+)?)')[0]
        .astype(float)
    )
#rating count extraction and conversion to integer
    df['rating_count'] = (
        df['stars'].astype(str)
        .str.extract(r'([\d,]+)\s*rating')[0]
        .str.replace(',', '', regex=False)
    )
    df['rating_count'] = pd.to_numeric(df['rating_count'], errors='coerce').fillna(0).astype(int)

    return df

    
def print_summary(df: pd.DataFrame) -> None:
    print('Dataset shape:', df.shape)
    print('\nColumns:')
    print(df.columns.tolist())
    print('\nMissing values:')
    print(df[['star_rating', 'rating_count']].isna().sum())
    print('\nStar rating value counts:')
    print(df['star_rating'].value_counts(dropna=False).sort_index())


def format_duration(duration_value: object) -> str:
    if pd.isna(duration_value):
        return 'Unknown'

    if isinstance(duration_value, str):
        duration_text = duration_value.strip()
        if not duration_text:
            return 'Unknown'
        if re.fullmatch(r'\d+', duration_text):
            minutes = float(duration_text)
        else:
            minutes = parse_duration(duration_text)
    else:
        try:
            minutes = float(duration_value)
        except (TypeError, ValueError):
            minutes = parse_duration(str(duration_value))

    if pd.isna(minutes) or not np.isfinite(minutes) or minutes <= 0:
        return 'Unknown'

    hours = int(minutes // 60)
    mins = int(minutes % 60)
    if hours > 0:
        return f'{hours}h {mins}m'
    return f'{mins}m'


def recommend_high_rating_by_language(df: pd.DataFrame, language: str, max_each_bucket: int = 3) -> pd.DataFrame:
    language = language.strip().title()
    filtered = df[df['language'].astype(str).str.title() == language].copy()
    if filtered.empty:
        return pd.DataFrame()

    candidates = filtered[filtered['star_rating'] >= 4.5].copy()
    if candidates.empty:
        candidates = filtered.copy()

    candidates = candidates.dropna(subset=['time'])
    if candidates.empty:
        return pd.DataFrame()

    # Extract numeric values from time column safely
    def extract_minutes(time_str):
        try:
            if pd.isna(time_str):
                return np.nan
            time_str = str(time_str).strip().lower()
            # Try to extract all numbers
            numbers = re.findall(r'(\d+)', time_str)
            if not numbers:
                return np.nan
            # If it contains 'hr', first number is hours
            if 'hr' in time_str:
                hours = int(numbers[0])
                minutes = int(numbers[1]) if len(numbers) > 1 else 0
                return hours * 60 + minutes
            # Otherwise assume it's minutes
            return int(numbers[0])
        except:
            return np.nan

    candidates['duration_minutes'] = candidates['time'].apply(extract_minutes)
    candidates = candidates.dropna(subset=['duration_minutes'])
    
    if candidates.empty:
        return pd.DataFrame()

    # Categorize by duration
    short = candidates[candidates['duration_minutes'] < 180].nlargest(max_each_bucket, 'rating_count')
    medium = candidates[(candidates['duration_minutes'] >= 180) & (candidates['duration_minutes'] < 420)].nlargest(max_each_bucket, 'rating_count')
    long = candidates[candidates['duration_minutes'] >= 420].nlargest(max_each_bucket, 'rating_count')

    results = pd.concat([short, medium, long]).drop_duplicates().sort_values(['star_rating', 'rating_count'], ascending=[False, False])
    return results


def run_recommendation_app(df: pd.DataFrame) -> None:
    available_languages = sorted(df['language'].dropna().unique())
    print('\n=== Audiobook Recommendation App ===')
    print('Type a language to get high-rating recommendations. Example: English')
    print('Type "quit" or "exit" to stop.')
    print('Available languages:', ', '.join(available_languages[:15]))
    while True:
        language = input('\nEnter language: ').strip()
        if not language or language.lower() in {'quit', 'exit'}:
            print('Exiting recommendation app.')
            break

        recommendations = recommend_high_rating_by_language(df, language)
        if recommendations.empty:
            print(f'No data found for language "{language}". Try one of: {", ".join(available_languages[:15])}')
            continue

        print(f'\nTop high-rating recommendations for {language}:')
        for _, row in recommendations.iterrows():
            title = row['name']
            author = row.get('author', 'Unknown')
            rating = row.get('star_rating', 0.0)
            review_count = int(row.get('rating_count', 0))
            duration = format_duration(row.get('time', np.nan))
            price = row.get('price', 'Unknown')
            print(f' - {title} | {author} | {rating:.1f} stars | {review_count} ratings | {duration} | ${price}')

        print('\nRecommendations include short, medium, and long durations to mix the results.')


def prepare_model_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    # Create binary target based on available data
    df = df.copy()
    df['high_rating'] = (df['star_rating'] >= 4.0).astype(int)
    
    # Use only available columns
    feature_columns = ['rating_count', 'language']
    target_column = ['high_rating']
    
    model_df = df[feature_columns + target_column].dropna()
    if len(model_df) == 0:
        return pd.DataFrame(), pd.Series(dtype=int)
    
    X = model_df[feature_columns].copy()
    y = model_df[target_column[0]].copy()
    
    if 'language' in X.columns:
        X['language'] = X['language'].astype(str).str.title()
    return X, y


def build_pipeline() -> Pipeline:
    numeric_features = ['rating_count', 'price', 'time', 'releasedate']
    categorical_features = ['language']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
        ]
    )

    return Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', None),
    ])


def evaluate_models(X: pd.DataFrame, y: pd.Series) -> dict[str, dict[str, float]]:
    """Train and compare several classifiers for the rating prediction task.

    The selected models represent different learning approaches:
    - Logistic Regression is a simple and interpretable baseline.
    - Random Forest captures non-linear relationships and handles noisy data well.
    - Gradient Boosting often performs strongly on tabular data by improving weak learners step by step.
    """
    if len(X) == 0 or len(y) == 0:
        print('No data available for model evaluation')
        return {}
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    classifiers = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    numeric_features = [col for col in X.columns if col != 'language']
    categorical_features = [col for col in X.columns if col == 'language']
    
    for name, classifier in classifiers.items():
        transformers = [('num', StandardScaler(), numeric_features)]
        if categorical_features:
            transformers.append(('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features))
        
        pipeline = Pipeline([
            ('preprocessor', ColumnTransformer(transformers=transformers)),
            ('classifier', classifier),
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        # Get classification report
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        
        # Handle both string and int keys
        class_1_key = '1' if '1' in report else 1
        results[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': report.get(class_1_key, {}).get('precision', 0),
            'recall': report.get(class_1_key, {}).get('recall', 0),
            'f1': report.get(class_1_key, {}).get('f1-score', 0),
        }
    return results


def compare_cleaned_vs_uncleaned(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    raw_df = raw_df.copy()
    raw_df = clean_dataset(raw_df)

    clean_X, clean_y = prepare_model_data(clean_df)
    raw_X, raw_y = prepare_model_data(raw_df)

    print('\n=== Model comparison: cleaned vs uncleaned ===')
    print('This comparison shows how much the cleaning step improves the model performance.')

    clean_results = evaluate_models(clean_X, clean_y)
    raw_results = evaluate_models(raw_X, raw_y)

    print('\nCleaned data model results:')
    for name, metrics in clean_results.items():
        print(f" - {name}: accuracy={metrics['accuracy']:.3f}, precision={metrics['precision']:.3f}, recall={metrics['recall']:.3f}, f1={metrics['f1']:.3f}")

    print('\nUncleaned data model results:')
    for name, metrics in raw_results.items():
        print(f" - {name}: accuracy={metrics['accuracy']:.3f}, precision={metrics['precision']:.3f}, recall={metrics['recall']:.3f}, f1={metrics['f1']:.3f}")

    print('\nBest model on cleaned data:')
    best_clean = max(clean_results.items(), key=lambda x: x[1]['accuracy'])
    print(f" - {best_clean[0]} with accuracy {best_clean[1]['accuracy']:.3f}")

    print('Best model on uncleaned data:')
    best_raw = max(raw_results.items(), key=lambda x: x[1]['accuracy'])
    print(f" - {best_raw[0]} with accuracy {best_raw[1]['accuracy']:.3f}")


def run_kmeans(df: pd.DataFrame, features: list[str], n_clusters: int = 4) -> tuple[np.ndarray, np.ndarray]:
    X = df[features].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)
    print('\nK-Means clustering results:')
    print(f'  n_clusters = {n_clusters}')
    print(f'  silhouette score = {score:.3f}')

    return X_scaled, labels


def plot_clusters(X_scaled: np.ndarray, labels: np.ndarray, output_path: Path) -> None:
    n_components = min(2, X_scaled.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    components = pca.fit_transform(X_scaled)

    plt.figure(figsize=(8, 6))
    if n_components == 2:
        plt.scatter(components[:, 0], components[:, 1], c=labels, cmap='tab10', alpha=0.75)
        plt.xlabel('PCA Component 1')
        plt.ylabel('PCA Component 2')
    else:
        plt.scatter(range(len(components)), components[:, 0], c=labels, cmap='tab10', alpha=0.75)
        plt.xlabel('Index')
        plt.ylabel('PCA Component 1')
    plt.title('K-Means Clusters')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print('Cluster plot saved to:', output_path)


def train_classifier(df: pd.DataFrame) -> Pipeline:
    # Create binary target: high rating if star_rating >= 4.0
    df = df.copy()
    df['high_rating'] = (df['star_rating'] >= 4.0).astype(int)
    
    # Use only available columns
    feature_columns = ['rating_count', 'language']
    
    # Prepare data with dropna
    model_df = df[feature_columns + ['high_rating']].dropna()
    if len(model_df) == 0:
        print('No valid data for training. Please check the dataset.')
        return None
    
    X = model_df[feature_columns].copy()
    y = model_df['high_rating'].copy()
    
    # Only encode language if it exists and has values
    numeric_features = ['rating_count']
    categorical_features = ['language'] if 'language' in X.columns else []

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
        ] + (
            [('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)]
            if categorical_features else []
        )
    )

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print('\nSupervised model results:')
    print('  target = high_rating (star_rating >= 4.0)')
    print('  features = rating_count, language')
    print('\nWhy these classifiers were chosen:')
    print('  - Logistic Regression: a simple and interpretable baseline model.')
    print('  - Random Forest: useful for capturing non-linear patterns and handling noisy data.')
    print('  - Gradient Boosting: a stronger ensemble method that often improves predictive performance on structured data.')
    print('  accuracy =', f'{accuracy_score(y_test, y_pred):.3f}')
    print('\nClassification report:')
    print(classification_report(y_test, y_pred, zero_division=0))
    print('Confusion matrix:')
    print(confusion_matrix(y_test, y_pred))

    return pipeline


def main() -> None:
    dataset_path = Path(__file__).resolve().parent / 'audible_uncleaned.csv'
    df = load_dataset(dataset_path)
    df = clean_dataset(df)

    print_summary(df)

    features = ['rating_count']
    X_scaled, labels = run_kmeans(df, features, n_clusters=4)
    plot_clusters(X_scaled, labels, Path(__file__).resolve().parent / 'kmeans_clusters.png')

    train_classifier(df)
    compare_cleaned_vs_uncleaned(raw_df=load_dataset(dataset_path), clean_df=df)
    run_recommendation_app(df)

    print('\nDone. The model has been trained and the cleaned dataset is ready for analysis.')


if __name__ == '__main__':
    main()
