This project aims to support Hepatitis C detection and staging through two independent approaches: one using clinical and biomarker data with machine learning, and the other using medical imaging with deep learning. Both methods work separately, but together they provide a broader understanding of the patient’s condition.

Machine Learning:

The machine learning component focuses on classifying the stage of Hepatitis C using biomarker and clinical information. This part of the project uses algorithms such as Random Forest and AutoML to analyze numerical and categorical medical features. After preprocessing the dataset—including cleaning, feature encoding, and normalization—the models are trained to distinguish between four stages (1 to 4) of the disease. Random Forest is used due to its robustness with structured data and ability to rank feature importance, while AutoML helps test multiple models and automatically select the best-performing configuration. The final ML model outputs a predicted stage based on the patient’s laboratory results and clinical indicators.

Deep Learning:

The deep learning component focuses on analyzing medical images to identify areas potentially affected by Hepatitis C. A CNN model based on EfficientNet-B3 is used due to its strong performance and efficiency in image-based classification tasks. The model processes an uploaded image by resizing, normalizing, and extracting features through deep convolutional layers. Once trained, it can highlight or classify specific regions that may show Hepatitis C–related abnormalities, depending on your implementation. This approach allows image-based detection, offering a complementary perspective to the biomarker-driven machine learning system.
