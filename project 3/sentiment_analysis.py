from textblob import TextBlob

print("===== Twitter Sentiment Analysis =====")

while True:
    tweet = input("\nEnter a Tweet (type 'exit' to quit): ")

    if tweet.lower() == "exit":
        print("Program Ended.")
        break

    analysis = TextBlob(tweet)
    polarity = analysis.sentiment.polarity

    if polarity > 0:
        sentiment = "Positive 😊"
    elif polarity < 0:
        sentiment = "Negative 😞"
    else:
        sentiment = "Neutral 😐"

    print("\nPredicted Sentiment:", sentiment)
    print("Polarity Score:", round(polarity, 2))