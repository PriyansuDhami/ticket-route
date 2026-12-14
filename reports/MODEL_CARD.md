# TicketRoute model card

Four-topic document routing proxy using 20 Newsgroups. Headers, footers and quotes removed; empty/exact-normalized duplicates removed. Original test data remains held out, excluding normalized overlap with development documents.

Training-only TF-IDF and logistic regression; sigmoid calibration uses a separate split; threshold uses a third development split. No test-based retraining or threshold choice.

Test macro-F1: 0.853; coverage at validation-selected threshold: 92.5%; accepted error: 0.10620792819745699. Confidence is not a guarantee or a validated out-of-domain detector. The validation error budget is not guaranteed on test/new data.

Local latency measurements exclude HTTP/network overhead and cold-start loading. This is not a production SLA. Source messages are historical and can contain offensive material; raw content is not redistributed. Do not use this proxy as evidence of actual support-ticket performance. Retraining is required before serving on a clean checkout; only trusted joblib artifacts should be loaded.
