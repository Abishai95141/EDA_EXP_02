# Experiment 2: EDA in Netflix Shows & Movies Dataset

## Aim

To perform Exploratory Data Analysis (EDA) on the Netflix shows and movies dataset and derive insights about content types, missing values, titles, countries, ratings, genres, release years, and Netflix additions over time.

## Algorithm / Procedure

1. Load and Explore the Dataset
   - Load the Netflix dataset into a Pandas DataFrame.
   - Display the first five and last five records.
   - Find the shape, column names, data types, dataset information, and statistical summary.

2. Analyze Missing Values
   - Identify missing values in each column.
   - Calculate the percentage of missing values.
   - Replace missing values in director, country, cast, and rating columns.
   - Create another DataFrame by removing rows containing missing values in director and country columns.

3. Perform Data Indexing and Selection
   - Select only Movie records.
   - Select only TV Show records.
   - Select title, country, and release_year columns.
   - Select rows from index 100 to 120.
   - Select movies released after 2018.
   - Select titles produced in India.
   - Select TV Shows from the United States.
   - Select movies with rating PG-13.

4. Create New Columns
   - Create Title Length.
   - Create Movie Age.
   - Create Is Recent Content.
   - Find the longest title.
   - Find the shortest title.
   - Calculate average Movie Age.
   - Find the oldest content.
   - Find the newest content.

5. Perform Vectorized String Operations
   - Convert titles to uppercase.
   - Convert titles to lowercase.
   - Find the length of each title.
   - Find titles containing Love.
   - Find titles containing Life.
   - Find titles starting with The.
   - Find titles ending with Story.
   - Extract the first genre and create Primary Genre.

6. Perform Aggregation and Grouping
   - Find the number of Movies and TV Shows.
   - Find the average release year by content type.
   - Find the number of titles in each rating category.

7. Perform Frequency Analysis
   - Find the top 10 countries with the highest number of titles.
   - Find the top 10 directors by number of titles.
   - Find the top 10 most common genres.

8. Create Pivot Tables
   - Create a pivot table showing Movies and TV Shows across countries.
   - Create a pivot table showing Movies and TV Shows by release year.

9. Perform Hierarchical Indexing
   - Create a MultiIndex using Country and Type.
   - Display Movies from India.
   - Display TV Shows from the United States.

10. Combine DataFrames
   - Split the dataset into Movies and TV Shows.
   - Concatenate the Movies and TV Shows DataFrames.
   - Create separate DataFrames for Title & Director and Title & Country.
   - Merge the DataFrames using the title column.

11. Analyze Netflix Additions Over Time
   - Convert date_added into datetime format.
   - Extract Year Added.
   - Extract Month Added.
   - Analyze the number of Movies and TV Shows added each year.
   - Analyze the number of Movies and TV Shows added each month.

12. Generate Summary Report
   - Find the country with the highest Netflix content.
   - Find the year with the highest number of additions.
   - Find the most common rating.
   - Find the most common genre.
   - Calculate the percentage of Movies and TV Shows.
   - Record five meaningful observations.

## Program

### NAME : Abishai K C

### REG NO. : 212223240002

### 1. Load and Explore the Dataset

```python
import pandas as pd

url = "https://raw.githubusercontent.com/allenkong221/netflix-titles-dataset/main/netflix_titles.csv"
df = pd.read_csv(url)

print("\nFirst 5 Rows")
print(df.head())

print("\nLast 5 Rows")
print(df.tail())

print("\nShape of Dataset")
print(df.shape)

print("\nColumn Names")
print(df.columns)

print("\nData Types")
print(df.dtypes)

print("\nDataset Information")
df.info()

print("\nStatistical Summary")
print(df.describe(include="all"))

df_original = df.copy()
```

### 2. Analyze Missing Values

```python
print("\nMissing Values")
print(df.isnull().sum())

print("\nMissing Value Percentage")
print(((df.isnull().sum() / len(df)) * 100).round(2))

df["director"] = df["director"].fillna("Unknown")
df["country"] = df["country"].fillna("Unknown")
df["cast"] = df["cast"].fillna("Not Available")
df["rating"] = df["rating"].fillna("Not Rated")

clean_df = df_original.dropna(subset=["director", "country"])

print("\nClean Data Shape")
print(clean_df.shape)
```

### 3. Perform Data Indexing and Selection

```python
movies = df[df["type"] == "Movie"]

tvshows = df[df["type"] == "TV Show"]

print("\nOnly Movies")
print(movies.head())

print("\nOnly TV Shows")
print(tvshows.head())

print("\nSelected Columns")
print(df[["title", "country", "release_year"]].head())

print("\nRows from Index 100 to 120")
print(df.iloc[100:121])

print("\nMovies Released After 2018")
print(df[(df["type"] == "Movie") &
         (df["release_year"] > 2018)].head())

print("\nTitles Produced in India")
print(df[df["country"].str.contains("India", na=False)].head())

print("\nTV Shows from United States")
print(df[(df["type"] == "TV Show") &
         (df["country"].str.contains("United States", na=False))].head())

print("\nMovies with Rating PG-13")
print(df[(df["type"] == "Movie") &
         (df["rating"] == "PG-13")].head())
```

### 4. Create New Columns

```python
df["Title_Length"] = df["title"].str.len()

df["Movie_Age"] = 2026 - df["release_year"]

df["Is_Recent_Content"] = df["release_year"] >= 2020

print("\nLongest Title")
print(df.loc[df["Title_Length"].idxmax(), "title"])

print("\nShortest Title")
print(df.loc[df["Title_Length"].idxmin(), "title"])

print("\nAverage Movie Age")
print(df["Movie_Age"].mean())

print("\nOldest Content")
print(df.loc[df["release_year"].idxmin(),
            ["title", "release_year"]])

print("\nNewest Content")
print(df.loc[df["release_year"].idxmax(),
            ["title", "release_year"]])
```

### 5. Perform Vectorized String Operations

```python
df["Title_Upper"] = df["title"].str.upper()

df["Title_Lower"] = df["title"].str.lower()

df["Title_Length"] = df["title"].str.len()

print("\nTitles in Uppercase")
print(df[["title", "Title_Upper"]].head())

print("\nTitles in Lowercase")
print(df[["title", "Title_Lower"]].head())

print("\nLength of Each Title")
print(df[["title", "Title_Length"]].head())

print("\nTitles Containing Love")
print(df[df["title"].str.contains("Love", case=False, na=False)]
      [["title"]])

print("\nTitles Containing Life")
print(df[df["title"].str.contains("Life", case=False, na=False)]
      [["title"]])

print("\nTitles Starting with The")
print(df[df["title"].str.startswith("The", na=False)]
      [["title"]])

print("\nTitles Ending with Story")
print(df[df["title"].str.endswith("Story", na=False)]
      [["title"]])

df["Primary_Genre"] = df["listed_in"].str.split(",").str[0].str.strip()

print("\nPrimary Genre")
print(df[["title", "Primary_Genre"]].head())
```

### 6. Perform Aggregation and Grouping

```python
print("\nNumber of Movies and TV Shows")
print(df.groupby("type").size())

print("\nAverage Release Year by Content Type")
print(df.groupby("type")["release_year"].mean())

print("\nNumber of Titles in Each Rating Category")
print(df.groupby("rating").size())
```

### 7. Perform Frequency Analysis

```python
print("\nTop 10 Countries")
print(df["country"].value_counts().head(10))

print("\nTop 10 Directors")
print(df["director"].value_counts().head(10))

print("\nTop 10 Genres")
genres = df["listed_in"].str.split(",").explode().str.strip()
print(genres.value_counts().head(10))
```

### 8. Create Pivot Tables

```python
country_pivot = pd.pivot_table(
    df,
    index="country",
    columns="type",
    values="title",
    aggfunc="count",
    fill_value=0
)

print("\nDistribution of Movies and TV Shows Across Countries")
print(country_pivot)

year_pivot = pd.pivot_table(
    df,
    index="release_year",
    columns="type",
    values="title",
    aggfunc="count",
    fill_value=0
)

print("\nDistribution of Movies and TV Shows by Release Year")
print(year_pivot)
```

### 9. Perform Hierarchical Indexing (MultiIndex)

```python
multi_df = df.set_index(["country", "type"]).sort_index()

print("\nMovies from India")
print(multi_df.loc[("India", "Movie")].head())

print("\nTV Shows from United States")
print(multi_df.loc[("United States", "TV Show")].head())
```

### 10. Combine DataFrames

```python
combined_df = pd.concat([movies, tvshows])

print("\nCombined DataFrame")
print(combined_df.head())

title_director = df[["title", "director"]]

title_country = df[["title", "country"]]

merged_df = pd.merge(
    title_director,
    title_country,
    on="title"
)

print("\nMerged DataFrame")
print(merged_df.head())
```

### 11. Analyze Netflix Additions Over Time

```python
df["date_added"] = pd.to_datetime(
    df["date_added"],
    format="mixed",
    errors="coerce"
)

df["Year_Added"] = df["date_added"].dt.year

df["Month_Added"] = df["date_added"].dt.month_name()

print("\nMovies and TV Shows Added Each Year")
print(df.groupby(["Year_Added", "type"])
      .size()
      .unstack(fill_value=0))

print("\nMovies and TV Shows Added Each Month")
print(df.groupby(["Month_Added", "type"])
      .size()
      .unstack(fill_value=0))
```

### 12. Generate Summary Report

```python
print("\nCountry with Highest Content:")
print(df["country"].value_counts().idxmax())

print("\nYear with Highest Additions:")
print(df["Year_Added"].value_counts().idxmax())

print("\nMost Common Rating:")
print(df["rating"].value_counts().idxmax())

print("\nMost Common Genre:")
print(df["listed_in"].str.split(",")
      .explode()
      .str.strip()
      .value_counts()
      .idxmax())

print("\nPercentage of Movies and TV Shows")
print((df["type"].value_counts(normalize=True) * 100).round(2))

print("\nFive Meaningful Observations")

print("1. Movies form the larger portion of the Netflix dataset compared with TV Shows.")

print("2. The country with the highest number of Netflix titles has the largest contribution to the dataset.")

print("3. The most common rating represents the audience category with the highest number of titles.")

print("4. The most common genre indicates the type of content that appears most frequently in the Netflix catalog.")

print("5. The yearly addition analysis shows how Netflix content availability has changed over time.")
```

## Output

### Output 1: First 5 Rows

<img width="1213" height="522" alt="image" src="https://github.com/user-attachments/assets/60f5b4e8-6ae6-4caf-b0c1-be177d9ba7ad" />

---

### Output 2: Last 5 Rows

<img width="1217" height="513" alt="image" src="https://github.com/user-attachments/assets/3af995e6-a8c0-42ef-9d47-a2c4b76e3419" />

---

### Output 3: Shape of Dataset

<img width="195" height="33" alt="image" src="https://github.com/user-attachments/assets/e1c7d317-cc36-45d7-a858-9cb5cd3da6db" />

---

### Output 4: Column Names
<img width="657" height="80" alt="image" src="https://github.com/user-attachments/assets/fb49722d-2f3e-4d2b-8077-e59fc48220cc" />

---

### Output 5: Data Types

<img width="327" height="273" alt="image" src="https://github.com/user-attachments/assets/6df5a894-4b35-4464-8d47-f870a1237d32" />

---

### Output 6: Dataset Information

<img width="407" height="395" alt="image" src="https://github.com/user-attachments/assets/faefa472-266a-4e37-a15a-c442099a4201" />

---

### Output 7: Statistical Summary

<img width="1216" height="493" alt="image" src="https://github.com/user-attachments/assets/d39f35c5-b6b8-4a41-bcd8-c8816f242423" />

---

### Output 8: Missing Values

<img width="367" height="732" alt="image" src="https://github.com/user-attachments/assets/40837c42-7c1a-4b79-aa8a-07d86f15e81c" />

---

### Output 9: Missing Value Percentage

<img width="1742" height="793" alt="image" src="https://github.com/user-attachments/assets/55c65f43-97d7-4568-82a2-fc53bf979925" />

---

### Output 10: Clean Data Shape

<img width="287" height="47" alt="image" src="https://github.com/user-attachments/assets/e13c4e0c-4250-4d45-8844-30b3a332df48" />

---

### Output 11: Only Movie Records

<img width="888" height="865" alt="image" src="https://github.com/user-attachments/assets/5bbc8d96-a206-4a37-9584-019e92f3089f" />

---

### Output 12: Only TV Show Records

<img width="885" height="762" alt="image" src="https://github.com/user-attachments/assets/c65d126f-a442-43a7-ba08-3bd89875f9b4" />

---

### Output 13: Selected Columns

<img width="606" height="357" alt="image" src="https://github.com/user-attachments/assets/8cf0e41f-09cb-4219-b0cf-4eda65c0a884" />

---

### Output 14: Rows from Index 100 to 120

<img width="432" height="778" alt="image" src="https://github.com/user-attachments/assets/0c0a5e89-456e-4e70-8e50-931e3d3101eb" />

---

### Output 15: Movies Released After 2018

<img width="905" height="882" alt="image" src="https://github.com/user-attachments/assets/7892223f-e995-4a84-b421-9f09bdaf3762" />

---

### Output 16: Titles Produced in India

<img width="893" height="892" alt="image" src="https://github.com/user-attachments/assets/bb2449ad-1c29-4d88-a43a-4c5436abf60b" />

---

### Output 17: TV Shows from the United States

<img width="895" height="768" alt="image" src="https://github.com/user-attachments/assets/367cdda3-17ad-4891-b714-e0fd045a7753" />

---

### Output 18: Movies with Rating PG-13

<img width="658" height="758" alt="image" src="https://github.com/user-attachments/assets/d7683cd7-ee1c-4f8f-8914-58816176f86f" />

---

### Output 19: New Columns

<img width="1002" height="606" alt="image" src="https://github.com/user-attachments/assets/18e13be9-00fe-46d3-ae1b-9a0369f723f3" />

---

### Output 20: Longest Title

<img width="512" height="307" alt="image" src="https://github.com/user-attachments/assets/03367502-1d5e-4a31-a19e-b208e358f725" />

---

### Output 21: Shortest Title

<img width="515" height="310" alt="image" src="https://github.com/user-attachments/assets/48d7dcf7-12e6-4a5b-8563-1a110a2b59f1" />

---

### Output 22: Average Movie Age

<img width="153" height="25" alt="image" src="https://github.com/user-attachments/assets/4c6d0ca3-c285-4ef5-912a-8c9ab104147d" />

---

### Output 23: Oldest Content

<img width="520" height="311" alt="image" src="https://github.com/user-attachments/assets/0270b122-de07-480b-9dc1-ddd59c6298ad" />

---

### Output 24: Newest Content

<img width="512" height="315" alt="image" src="https://github.com/user-attachments/assets/7e913f74-54fc-41b8-957a-6b56177fba85" />

---

### Output 25: Titles in Uppercase

<img width="372" height="192" alt="image" src="https://github.com/user-attachments/assets/363c10c4-ed4a-4fa4-a1d5-3220fab11281" />

---

### Output 26: Titles in Lowercase

<img width="378" height="195" alt="image" src="https://github.com/user-attachments/assets/2e52ec44-741e-4619-bc0b-1c7680c77240" />

---

### Output 27: Length of Each Title

<img width="415" height="257" alt="image" src="https://github.com/user-attachments/assets/48aff0a1-4206-457d-b1f9-40c48c2f9735" />

---

### Output 28: Titles Containing Love

<img width="893" height="937" alt="image" src="https://github.com/user-attachments/assets/f6bbd381-7504-45fb-a151-2d76c17af0ea" />

---

### Output 29: Titles Containing Life

<img width="642" height="741" alt="image" src="https://github.com/user-attachments/assets/1398db56-473e-4743-bf4c-35054d5a29d1" />

---

### Output 30: Titles Starting with The

<img width="652" height="817" alt="image" src="https://github.com/user-attachments/assets/921bf9d7-4f3d-4118-97e0-12746ee78137" />

---

### Output 31: Titles Ending with Story

<img width="862" height="753" alt="image" src="https://github.com/user-attachments/assets/f2c14dcf-7bbd-4068-b16d-00587c2543bb" />

---

### Output 32: Primary Genre

<img width="592" height="277" alt="image" src="https://github.com/user-attachments/assets/27d9062d-e051-4f70-a347-1375d0cb714c" />

---

### Output 33: Number of Movies and TV Shows

<img width="251" height="92" alt="image" src="https://github.com/user-attachments/assets/463e8d58-6227-4dbd-a51b-d87d2e861f62" />

---

### Output 34: Average Release Year by Content Type

<img width="331" height="91" alt="image" src="https://github.com/user-attachments/assets/bc2466ed-8c05-4886-83eb-ce74aba61c8f" />

---

### Output 35: Number of Titles in Each Rating Category

<img width="277" height="347" alt="image" src="https://github.com/user-attachments/assets/872edde0-6eea-47c1-927b-36e3712933ba" />

---

### Output 36: Top 10 Countries

<img width="288" height="255" alt="image" src="https://github.com/user-attachments/assets/07c4d7ae-aecb-4885-936e-739e9ec0e13e" />

---

### Output 37: Top 10 Directors

<img width="287" height="255" alt="image" src="https://github.com/user-attachments/assets/b40b0752-8eb9-4957-bad4-8929e8af8daa" />

---

### Output 38: Top 10 Genres

<img width="317" height="252" alt="image" src="https://github.com/user-attachments/assets/b02ed9ad-160d-4387-bde1-aaac4bb0866f" />

---

### Output 39: Distribution of Movies and TV Shows Across Countries

<img width="616" height="547" alt="image" src="https://github.com/user-attachments/assets/e5cffac0-f3be-4fec-9eaa-98363c977b55" />

---

### Output 40: Distribution of Movies and TV Shows by Release Year

<img width="358" height="560" alt="image" src="https://github.com/user-attachments/assets/1e6d2526-9cf9-472e-8577-9f1d970bec9c" />

---

### Output 41: Movies from India

<img width="630" height="885" alt="image" src="https://github.com/user-attachments/assets/2904f406-c7aa-43d1-90f5-1da341c2c799" />

---

### Output 42: TV Shows from the United States

<img width="661" height="817" alt="image" src="https://github.com/user-attachments/assets/f4a995a4-4f24-46fd-8a36-d0249401ac30" />

---

### Output 43: Concatenated Movies and TV Shows

<img width="901" height="271" alt="image" src="https://github.com/user-attachments/assets/1e4550de-8678-4389-bcd5-55a8e24841d6" />

---

### Output 44: Merged Title, Director and Country DataFrame

<img width="862" height="262" alt="image" src="https://github.com/user-attachments/assets/8877960b-f2ea-4c1f-8878-daed618dd217" />

---

### Output 45: Trend

<img width="392" height="330" alt="image" src="https://github.com/user-attachments/assets/2f661528-d59b-44bd-9fae-39361c6deef8" />

---

### Output 46: Country with Highest Netflix Content

<img width="276" height="96" alt="image" src="https://github.com/user-attachments/assets/bb3db5e2-4a62-44e5-ad9c-1f45cf4b2d87" />

---

### Output 47: Year with Highest Number of Additions

<img width="266" height="105" alt="image" src="https://github.com/user-attachments/assets/958b90c1-368e-4439-94e7-64e43f02d013" />

---

### Output 48: Most Common Rating

<img width="272" height="100" alt="image" src="https://github.com/user-attachments/assets/e10a4007-fcb8-45d8-8a52-c98ae5005a2c" />

---

### Output 49: Most Common Genre

<img width="291" height="100" alt="image" src="https://github.com/user-attachments/assets/56a6927b-b1a7-4610-8e96-eaa780cb73b8" />

---

### Output 50: Percentage of Movies and TV Shows

<img width="402" height="118" alt="image" src="https://github.com/user-attachments/assets/bbd5af91-cc12-455d-8e4c-b38e80a64236" />

---

### Output 51: Five Meaningful Observations

<img width="556" height="137" alt="image" src="https://github.com/user-attachments/assets/a07d05a5-0b9b-4730-9a7e-ffc7578097c0" />

---

## Result

The Netflix dataset was successfully analyzed using Pandas. The experiment demonstrated data exploration, missing value handling, indexing and filtering, new column creation, vectorized string operations, aggregation, frequency analysis, pivot tables, hierarchical indexing, DataFrame combination, and time-based analysis. Meaningful insights regarding Netflix content distribution, ratings, genres, countries, and content addition trends were successfully obtained.
