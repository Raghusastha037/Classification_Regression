import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder


class SmartPreprocessor:

    def handle_outliers_iqr(self, df, numeric_cols):
        df = df.copy()
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            df[col] = df[col].clip(lower, upper)

        return df

    def process(self, df, target_column, feature_columns):
        df = df.copy()

        df.columns = df.columns.str.strip()
        target_column = target_column.strip()
        feature_columns = [c.strip() for c in feature_columns]

        X = df[feature_columns]
        y = df[target_column]

        numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns
        categorical_cols = X.select_dtypes(include=["object"]).columns

        # 🔹 Outlier handling
        if len(numeric_cols) > 0:
            X[numeric_cols] = self.handle_outliers_iqr(
                X[numeric_cols], numeric_cols
            )

        # 🔹 Missing values
        if len(numeric_cols) > 0:
            X[numeric_cols] = SimpleImputer(
                strategy="mean"
            ).fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            X[categorical_cols] = SimpleImputer(
                strategy="most_frequent"
            ).fit_transform(X[categorical_cols])

            X = pd.get_dummies(
                X,
                columns=categorical_cols,
                drop_first=True
            )

        if y.dtype == "object":
            y = LabelEncoder().fit_transform(y)

        return X, y
