import os
import requests
from dotenv import load_dotenv
from serpapi import GoogleSearch
from sentence_transformers import SentenceTransformer, util

load_dotenv()
model = SentenceTransformer('all-MiniLM-L6-v2')


def get_news_articles(query, serpapi_api_key):
    """
    Fetches news articles from Google News using SerpApi.
    **MODIFICATION**: Now returns a list of dictionaries with title, link, and source.
    """
    params = {
        "engine": "google",
        "q": query,
        "tbm": "nws",
        "num": 15,
        "api_key": serpapi_api_key
    }
    try:
        search = GoogleSearch(params)
        results = search.get_dict()
        articles = results.get("news_results", [])

        # Return a list of article objects
        return [
            {
                "title": article.get("title"),
                "link": article.get("link"),
                "source": article.get("source"),
                "text_for_similarity": f"{article.get('title', '')} {article.get('snippet', '')}"
            }
            for article in articles
        ] if articles else []
    except Exception as e:
        print(f"Error fetching news articles: {e}")
        return []


def get_similarity(user_news, news_articles):
    """
    Calculates the highest similarity score and finds the source of that article.
    Returns a dictionary with the score and source.
    """
    if not news_articles:
        return {'score': 0.0, 'source': 'No articles found for comparison'}

    article_texts = [article['text_for_similarity'] for article in news_articles]
    input_embed = model.encode(user_news, convert_to_tensor=True)
    article_embeds = model.encode(article_texts, convert_to_tensor=True)

    similarity_scores = util.pytorch_cos_sim(input_embed, article_embeds)

    if similarity_scores.numel() > 0:
        # Find the highest score and its index in the list
        best_score = similarity_scores[0].max()
        best_score_index = similarity_scores[0].argmax()

        # Get the source from the corresponding article
        best_source = news_articles[best_score_index].get('source', 'Unknown Source')

        return {'score': best_score.item(), 'source': best_source}
    else:
        return {'score': 0.0, 'source': 'Could not calculate similarity'}


def check_with_google_fact_check(user_news, google_api_key):
    """Checks against Google Fact Check API."""
    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    params = {"query": user_news, "languageCode": "en-US", "key": google_api_key}

    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()

        if "claims" in data and data["claims"]:
            for claim in data["claims"]:
                if user_news.lower() in claim.get("text", "").lower():
                    if "claimReview" in claim and claim["claimReview"]:
                        review = claim["claimReview"][0]
                        rating = review.get("textualRating", "").lower()
                        review_url = review.get("url", "No URL provided")

                        verdict = None
                        if "false" in rating or "fake" in rating:
                            verdict = "FAKE"
                        elif "true" in rating or "accurate" in rating:
                            verdict = "REAL"

                        if verdict:
                            return {
                                "verdict": verdict,
                                "similarity": 0.0,
                                "source": "Google Fact Check",
                                "rating": rating.title(),
                                "url": review_url,
                                "related_articles": []  # No related articles needed for fact check
                            }
    except requests.exceptions.RequestException as e:
        print(f"Error calling Google Fact Check API: {e}")
    return None


def detect_news_truth(user_news, serpapi_key, google_factcheck_key, threshold=0.8):
    """
    Main detection function.
    **MODIFICATION**: Now saves the specific source of the best-matching article.
    """
    print(f"🔍 Checking: {user_news}")

    fact_check_result = check_with_google_fact_check(user_news, google_factcheck_key)
    if fact_check_result:
        print(f"✅ Google Fact Check Verdict: {fact_check_result['verdict']}")
        return fact_check_result

    print("ℹ️ No conclusive result from Google Fact Check, proceeding with similarity analysis.")
    retrieved_articles = get_news_articles(user_news, serpapi_key)

    if not retrieved_articles:
        print("⚠️ No trusted articles found for comparison.")
        return {
            "verdict": "UNVERIFIED",
            "similarity": 0.0,
            "source": "No trusted articles found for comparison.",
            "related_articles": []
        }

    # Get both the score and the best source from the updated function
    similarity_result = get_similarity(user_news, retrieved_articles)
    similarity_score = similarity_result['score']
    best_source = similarity_result['source']

    print(f"📊 Similarity Score: {similarity_score:.2f} (Best Source: {best_source})")

    verdict = "REAL" if similarity_score >= threshold else "FAKE"

    # Get top 3 articles to show as evidence
    top_articles = retrieved_articles[:3]

    return {
        "verdict": verdict,
        "similarity": similarity_score,
        "source": best_source,  # Use the specific source here!
        "related_articles": top_articles
    }
