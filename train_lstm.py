
for epoch in range(NUM_EPOCHS):
    print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")

    train_loss = train_epoch(model, train_loader, optimizer, criterion)
    val_loss = evaluate_epoch(model, val_loader, criterion)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), best_model_path)

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")

print("\nTraining complete!")
print(f"Best validation loss: {best_val_loss:.4f}")


# Save training history and loss curve
training_history = pd.DataFrame({
    "epoch": range(1, NUM_EPOCHS + 1),
    "training_loss": train_losses,
    "validation_loss": val_losses,
})
training_history.to_csv(OUTPUT_DIR / "lstm_training_history.csv", index=False)

plt.figure(figsize=(10, 5))
plt.plot(
    range(1, len(train_losses) + 1),
    train_losses,
    marker="o",
    label="Training Loss",
)
plt.plot(
    range(1, len(val_losses) + 1),
    val_losses,
    marker="o",
    label="Validation Loss",
)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("LSTM Training and Validation Loss")
plt.xticks(range(1, len(train_losses) + 1))
plt.legend()
plt.grid(True)
plt.savefig(
    OUTPUT_DIR / "lstm_loss_curve.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()


# Load the best checkpoint before generating test predictions
model.load_state_dict(torch.load(best_model_path, map_location=device))
model.eval()


# Headline generation
def generate_headline(model, article, vocab, max_length=MAX_HEADLINE_LEN):
    model.eval()

    tokens = tokenize(article)
    article_ids = vocab.encode(tokens)
    article_ids = article_ids[:MAX_ARTICLE_LEN - 1]
    article_ids.append(EOS_IDX)

    src = torch.tensor(
        article_ids, dtype=torch.long
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(src)
        hidden = hidden[-1]
        cell = cell[-1]
        src_mask = src != PAD_IDX

        input_token = torch.tensor(
            [SOS_IDX], dtype=torch.long, device=device
        )
        generated_tokens = []

        for _ in range(max_length):
            prediction, hidden, cell, _ = model.decoder(
                input_token,
                hidden,
                cell,
                encoder_outputs,
                src_mask,
            )

            predicted_token = prediction.argmax(1).item()

            if predicted_token == EOS_IDX:
                break

            generated_tokens.append(predicted_token)
            input_token = torch.tensor(
                [predicted_token], dtype=torch.long, device=device
            )

    words = vocab.decode(generated_tokens)
    return " ".join(words)


# Generate and export predictions for the test set
lstm_predictions = [
    generate_headline(model, article, vocab)
    for article in test_articles
]

lstm_results = pd.DataFrame({
    "article": test_articles,
    "reference": test_headlines,
    "prediction": lstm_predictions,
})

predictions_path = OUTPUT_DIR / "lstm_predictions.csv"
lstm_results.to_csv(predictions_path, index=False)

print(f"Saved {len(lstm_results)} test predictions to {predictions_path}")
print("Saved model, training history, and loss curve in:", OUTPUT_DIR)
