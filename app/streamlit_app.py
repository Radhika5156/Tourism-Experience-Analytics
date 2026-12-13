
import streamlit as st
import pandas as pd
import sqlite3
import joblib
import plotly.express as px

from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_PATH = BASE_DIR / "reports"
MODEL_PATH = BASE_DIR / "models"
CHART_PATH = REPORT_PATH / "charts"

# =====================================================
# 2. CUSTOM DESIGN / CSS
# =====================================================

st.markdown("""
<style>

.main {
    background-color: #f5f8fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #10243a;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stSidebar"] .stRadio label {
    font-size: 15px;
}

h1 {
    color: #15324b;
    font-weight: 800;
}

h2, h3 {
    color: #1b4965;
    font-weight: 700;
}

.metric-card {
    background: linear-gradient(135deg, #ffffff, #eaf3fb);
    padding: 20px;
    border-radius: 14px;
    border-left: 5px solid #168aad;
    box-shadow: 0 3px 12px rgba(0,0,0,0.06);
    text-align: center;
    min-height: 115px;
}

.metric-title {
    color: #526777;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #12344d;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.info-card {
    background-color: #eaf4f8;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #c8e2ec;
}

div.stButton > button {
    background-color: #168aad;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 0.55rem 1.2rem;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #126782;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD DATASET
# =====================================================

@st.cache_data
def load_data():

    file_path = REPORT_PATH / "tourism_master_dataset.csv"

    data = pd.read_csv(file_path)

    data = data.rename(columns={
        "VisitMode_x": "VisitModeId",
        "VisitMode_y": "VisitMode"
    })

    return data


# =====================================================
# 4. LOAD MACHINE LEARNING MODELS
# =====================================================

@st.cache_resource
def load_models():

    rating_model = joblib.load(
        MODEL_PATH / "best_rating_model.pkl"
    )

    visit_model = joblib.load(
        MODEL_PATH / "best_visiting_mode_model.pkl"
    )

    recommendation_model = joblib.load(
        MODEL_PATH / "tourism_recommendation_model.pkl"
    )

    return (
        rating_model,
        visit_model,
        recommendation_model
    )


# Load application data and models

try:

    df = load_data()

    (
        rating_model,
        visit_model,
        recommendation_model
    ) = load_models()

except Exception as error:

    st.error("Unable to load the project data or models.")

    st.exception(error)

    st.stop()


# =====================================================
# 5. HELPER FUNCTION: KPI CARD
# =====================================================

def show_metric(title, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("# 🌍 Tourism Analytics")

st.sidebar.markdown(
    "### Experience the world through data"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Exploratory Data Analysis",
        "Rating Prediction",
        "Visit Mode Prediction",
        "Attraction Recommendation",
        "SQL Analysis"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("### 📌 Project Information")

st.sidebar.write("**Project:** Tourism Experience Analytics")

st.sidebar.write("**Technology:** Python")

st.sidebar.write("**Machine Learning:** Scikit-learn")

st.sidebar.write("**Dashboard:** Streamlit")

st.sidebar.markdown("---")

st.sidebar.caption(
    "Tourism Experience Analytics | 2026"
)


# =====================================================
# 7. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("🌍 Tourism Experience Analytics")

    st.markdown(
        "### Global Tourism Insights & Performance Dashboard"
    )

    st.write(
        "Discover tourist behaviour, popular attractions, "
        "travel patterns and visitor satisfaction."
    )

    st.markdown("---")

    # ---------------- FILTERS ----------------

    st.subheader("🔎 Dashboard Filters")

    filter1, filter2, filter3, filter4 = st.columns(4)

    country_options = (
        ["All Countries"]
        + sorted(df["Country"].dropna().unique().tolist())
    )

    continent_options = (
        ["All Continents"]
        + sorted(df["Continent"].dropna().unique().tolist())
    )

    year_options = (
        ["All Years"]
        + sorted(df["VisitYear"].dropna().unique().tolist())
    )

    month_options = ["All Months"] + list(range(1, 13))

    with filter1:

        selected_country = st.selectbox(
            "Country",
            country_options,
            key="dashboard_country"
        )

    with filter2:

        selected_continent = st.selectbox(
            "Continent",
            continent_options,
            key="dashboard_continent"
        )

    with filter3:

        selected_year = st.selectbox(
            "Year",
            year_options,
            key="dashboard_year"
        )

    with filter4:

        selected_month = st.selectbox(
            "Month",
            month_options,
            key="dashboard_month"
        )

    # Apply filters

    filtered_df = df.copy()

    if selected_country != "All Countries":

        filtered_df = filtered_df[
            filtered_df["Country"] == selected_country
        ]

    if selected_continent != "All Continents":

        filtered_df = filtered_df[
            filtered_df["Continent"] == selected_continent
        ]

    if selected_year != "All Years":

        filtered_df = filtered_df[
            filtered_df["VisitYear"] == selected_year
        ]

    if selected_month != "All Months":

        filtered_df = filtered_df[
            filtered_df["VisitMonth"] == selected_month
        ]

    st.markdown("---")

    if filtered_df.empty:

        st.warning(
            "No records found for the selected filters. "
            "Please change your filters."
        )

    else:

        # ---------------- KPI CARDS ----------------

        st.subheader("📊 Tourism Overview")

        total_transactions = len(filtered_df)

        total_tourists = filtered_df["UserId"].nunique()

        total_attractions = filtered_df["AttractionId"].nunique()

        average_rating = filtered_df["Rating"].mean()

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            show_metric(
                "📋 Total Transactions",
                f"{total_transactions:,}"
            )

        with col2:

            show_metric(
                "👥 Total Tourists",
                f"{total_tourists:,}"
            )

        with col3:

            show_metric(
                "📍 Attractions",
                f"{total_attractions:,}"
            )

        with col4:

            show_metric(
                "⭐ Average Rating",
                f"{average_rating:.2f} / 5"
            )

        st.markdown("---")

        # ---------------- TOP ATTRACTIONS ----------------

        left, right = st.columns(2)

        with left:

            st.subheader("🏆 Top 10 Popular Attractions")

            top_attractions = (
                filtered_df["Attraction"]
                .value_counts()
                .head(10)
                .reset_index()
            )

            top_attractions.columns = [
                "Attraction",
                "Visits"
            ]

            fig = px.bar(
                top_attractions,
                x="Visits",
                y="Attraction",
                orientation="h",
                color="Visits",
                color_continuous_scale="Blues",
                template="plotly_white",
                text="Visits"
            )

            fig.update_layout(
                yaxis={
                    "categoryorder": "total ascending"
                },
                height=430,
                showlegend=False,
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # ---------------- VISITING MODE ----------------

        with right:

            st.subheader("🧳 Visiting Mode Distribution")

            mode_data = (
                filtered_df["VisitMode"]
                .value_counts()
                .reset_index()
            )

            mode_data.columns = [
                "Visit Mode",
                "Transactions"
            ]

            fig = px.pie(
                mode_data,
                names="Visit Mode",
                values="Transactions",
                hole=0.5,
                template="plotly_white",
                color_discrete_sequence=px.colors.qualitative.Set2
            )

            fig.update_layout(height=430)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.markdown("---")

        # ---------------- YEARLY TREND ----------------

        st.subheader("📈 Yearly Tourism Trend")

        yearly_data = (
            filtered_df.groupby("VisitYear")
            .size()
            .reset_index(name="Transactions")
            .sort_values("VisitYear")
        )

        fig = px.line(
            yearly_data,
            x="VisitYear",
            y="Transactions",
            markers=True,
            template="plotly_white",
            color_discrete_sequence=["#168aad"]
        )

        fig.update_layout(height=350)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ---------------- MONTHLY TREND ----------------

        left, right = st.columns(2)

        with left:

            st.subheader("📅 Monthly Tourism Trend")

            monthly_data = (
                filtered_df.groupby("VisitMonth")
                .size()
                .reset_index(name="Transactions")
                .sort_values("VisitMonth")
            )

            fig = px.bar(
                monthly_data,
                x="VisitMonth",
                y="Transactions",
                color="Transactions",
                color_continuous_scale="Teal",
                template="plotly_white"
            )

            fig.update_layout(
                height=350,
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # ---------------- RATINGS ----------------

        with right:

            st.subheader("⭐ Rating Distribution")

            rating_data = (
                filtered_df["Rating"]
                .value_counts()
                .sort_index()
                .reset_index()
            )

            rating_data.columns = [
                "Rating",
                "Count"
            ]

            fig = px.bar(
                rating_data,
                x="Rating",
                y="Count",
                color="Rating",
                text="Count",
                template="plotly_white",
                color_continuous_scale="Sunset"
            )

            fig.update_layout(
                height=350,
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # ---------------- DATA TABLE ----------------

        st.markdown("---")

        with st.expander("🔍 Explore Tourism Dataset"):

            st.dataframe(
                filtered_df.head(100),
                use_container_width=True
            )

        st.success(
            "Dashboard successfully updated using selected filters!"
        )


# =====================================================
# 8. EXPLORATORY DATA ANALYSIS
# =====================================================

elif page == "Exploratory Data Analysis":

    st.title("📊 Exploratory Data Analysis")

    st.write(
        "Explore the visual insights generated from "
        "the tourism dataset."
    )

    st.markdown("---")

    chart_files = [
        ("🏆 Top Attractions", "top_attractions.png"),
        ("⭐ Average Ratings", "average_ratings.png"),
        ("🧳 Visiting Modes", "visiting_modes.png"),
        ("🌎 Country Analysis", "country_analysis.png"),
        ("🌍 Continent Analysis", "continent_analysis.png"),
        ("📈 Yearly Trend", "yearly_trend.png"),
        ("📅 Monthly Trend", "monthly_trend.png"),
        ("📍 Attraction Types", "attraction_types.png"),
        ("⭐ Rating Distribution", "rating_distribution.png")
    ]

    for i in range(0, len(chart_files), 2):

        col1, col2 = st.columns(2)

        for column, item in zip(
            [col1, col2],
            chart_files[i:i + 2]
        ):

            title, filename = item

            image_path = CHART_PATH / filename

            with column:

                st.subheader(title)

                if image_path.exists():

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

                else:

                    st.warning(
                        f"Chart not found: {filename}"
                    )


# =====================================================
# 9. RATING PREDICTION
# =====================================================

elif page == "Rating Prediction":

    st.title("⭐ Tourist Rating Prediction")

    st.write(
        "Predict the expected tourist rating for an attraction "
        "using the trained regression model."
    )

    st.markdown("---")

    st.markdown(
        '<div class="info-card">'
        '<b>How it works:</b> Select travel details and an '
        'attraction. The trained machine learning model '
        'will estimate a rating between 1 and 5.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(" ")

    with st.form("rating_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            visit_year = st.number_input(
                "Visit Year",
                min_value=2000,
                max_value=2035,
                value=int(df["VisitYear"].median())
            )

            visit_month = st.selectbox(
                "Visit Month",
                list(range(1, 13))
            )

            visit_mode = st.selectbox(
                "Visiting Mode",
                sorted(df["VisitMode"].dropna().unique())
            )

            attraction = st.selectbox(
                "Select Attraction",
                sorted(df["Attraction"].dropna().unique())
            )

        with col2:

            attraction_type = df.loc[
                df["Attraction"] == attraction,
                "AttractionType"
            ].iloc[0]

            country = st.selectbox(
                "Tourist Country",
                sorted(df["Country"].dropna().unique())
            )

            continent = st.selectbox(
                "Tourist Continent",
                sorted(df["Continent"].dropna().unique())
            )

            st.info(
                f"Attraction Type: {attraction_type}"
            )

        submit_rating = st.form_submit_button(
            "⭐ Predict Tourist Rating",
            use_container_width=True
        )

    if submit_rating:

        input_data = pd.DataFrame([{
            "VisitYear": visit_year,
            "VisitMonth": visit_month,
            "VisitMode": visit_mode,
            "Attraction": attraction,
            "AttractionType": attraction_type,
            "Country": country,
            "Continent": continent
        }])

        prediction = rating_model.predict(input_data)[0]

        prediction = max(1, min(5, prediction))

        st.markdown("---")

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Rating",
                f"{prediction:.2f} / 5"
            )

        with col2:

            st.metric(
                "Selected Attraction",
                attraction
            )

        st.progress(
            float(prediction / 5)
        )

        st.success(
            "Rating prediction completed successfully!"
        )

        st.caption(
            "This is a model estimate, not a guaranteed visitor rating."
        )


# =====================================================
# 10. VISIT MODE PREDICTION
# =====================================================

elif page == "Visit Mode Prediction":

    st.title("🧳 Tourist Visit Mode Prediction")

    st.write(
        "Predict the likely visiting mode based on "
        "tourist and attraction information."
    )

    st.markdown("---")

    st.markdown(
        '<div class="info-card">'
        '<b>Prediction:</b> The classification model estimates '
        'whether the visit is likely to be Couples, Family, '
        'Friends, Solo or Business.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(" ")

    with st.form("visit_mode_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            visit_year = st.number_input(
                "Visit Year",
                min_value=2000,
                max_value=2035,
                value=int(df["VisitYear"].median()),
                key="mode_year"
            )

            visit_month = st.selectbox(
                "Visit Month",
                list(range(1, 13)),
                key="mode_month"
            )

            attraction = st.selectbox(
                "Select Attraction",
                sorted(df["Attraction"].dropna().unique()),
                key="mode_attraction"
            )

        with col2:

            attraction_type = df.loc[
                df["Attraction"] == attraction,
                "AttractionType"
            ].iloc[0]

            country = st.selectbox(
                "Tourist Country",
                sorted(df["Country"].dropna().unique()),
                key="mode_country"
            )

            continent = st.selectbox(
                "Tourist Continent",
                sorted(df["Continent"].dropna().unique()),
                key="mode_continent"
            )

            st.info(
                f"Attraction Type: {attraction_type}"
            )

        submit_mode = st.form_submit_button(
            "🧳 Predict Visit Mode",
            use_container_width=True
        )

    if submit_mode:

        input_data = pd.DataFrame([{
            "VisitYear": visit_year,
            "VisitMonth": visit_month,
            "Attraction": attraction,
            "AttractionType": attraction_type,
            "Country": country,
            "Continent": continent
        }])

        prediction = visit_model.predict(input_data)[0]

        st.markdown("---")

        st.subheader("Prediction Result")

        st.success(
            f"Predicted Visiting Mode: {prediction}"
        )

        st.caption(
            "This is a model prediction and may not reflect "
            "the tourist's actual travel behaviour."
        )


# =====================================================
# 11. ATTRACTION RECOMMENDATION
# =====================================================

elif page == "Attraction Recommendation":

    st.title("🎯 Attraction Recommendation System")

    st.write(
        "Discover attractions recommended using "
        "item-based collaborative filtering."
    )

    st.markdown("---")

    user_item_matrix = recommendation_model[
        "user_item_matrix"
    ]

    similarity_df = recommendation_model[
        "similarity_matrix"
    ]

    attraction_details = recommendation_model[
        "attraction_details"
    ]

    eligible_users = user_item_matrix[
        (user_item_matrix > 0).sum(axis=1) >= 2
    ]

    if eligible_users.empty:

        st.warning(
            "No eligible users found in the recommendation dataset."
        )

    else:

        st.markdown(
            '<div class="info-card">'
            '<b>How it works:</b> Select a tourist ID. '
            'The system uses similar attraction ratings to '
            'recommend attractions the tourist has not rated.'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(" ")

        user_id = st.selectbox(
            "Select Tourist User ID",
            eligible_users.index.tolist()
        )

        top_n = st.slider(
            "Number of Recommendations",
            min_value=1,
            max_value=10,
            value=5
        )

        if st.button(
            "🎯 Generate Recommendations",
            use_container_width=True
        ):

            user_ratings = user_item_matrix.loc[user_id]

            rated_attractions = user_ratings[
                user_ratings > 0
            ]

            recommendations = {}

            for attraction_id, rating in rated_attractions.items():

                similar_attractions = similarity_df[
                    attraction_id
                ]

                for recommended_id, similarity in (
                    similar_attractions.items()
                ):

                    if recommended_id in rated_attractions.index:
                        continue

                    if similarity <= 0:
                        continue

                    if recommended_id not in recommendations:

                        recommendations[recommended_id] = [0, 0]

                    recommendations[recommended_id][0] += (
                        similarity * rating
                    )

                    recommendations[recommended_id][1] += similarity

            st.markdown("---")

            st.subheader("Previously Rated Attractions")

            rated_details = attraction_details.loc[
                rated_attractions.index
            ].copy()

            rated_details["User Rating"] = (
                rated_attractions.values
            )

            st.dataframe(
                rated_details.reset_index()[
                    [
                        "Attraction",
                        "AttractionType",
                        "Country",
                        "User Rating"
                    ]
                ],
                use_container_width=True
            )

            if recommendations:

                scores = {
                    attraction_id: total_score / similarity_sum
                    for attraction_id, (
                        total_score,
                        similarity_sum
                    ) in recommendations.items()
                }

                result = pd.DataFrame(
                    scores.items(),
                    columns=[
                        "AttractionId",
                        "Recommendation Score"
                    ]
                )

                result = result.sort_values(
                    "Recommendation Score",
                    ascending=False
                ).head(top_n)

                result = result.merge(
                    attraction_details.reset_index(),
                    on="AttractionId",
                    how="left"
                )

                st.subheader("🌟 Recommended Attractions")

                st.dataframe(
                    result[
                        [
                            "Attraction",
                            "AttractionType",
                            "Country",
                            "Recommendation Score"
                        ]
                    ].round(2),
                    use_container_width=True
                )

                st.success(
                    f"Generated {len(result)} recommendations successfully!"
                )

            else:

                st.info(
                    "No new recommendations available for this tourist."
                )


# =====================================================
# 12. SQL ANALYSIS
# =====================================================

elif page == "SQL Analysis":

    st.title("🗄️ SQL Tourism Analysis")

    st.write(
        "Explore the tourism database using "
        "predefined SQL queries."
    )

    st.markdown("---")

    database_path = REPORT_PATH / "tourism_analytics.db"

    if database_path.exists():

        query_options = {

            "Total Transactions": """
                SELECT COUNT(*) AS Total_Transactions
                FROM tourism
            """,

            "Top 10 Attractions": """
                SELECT
                    Attraction,
                    COUNT(*) AS Total_Visits
                FROM tourism
                GROUP BY Attraction
                ORDER BY Total_Visits DESC
                LIMIT 10
            """,

            "Country Analysis": """
                SELECT
                    Country,
                    COUNT(DISTINCT UserId) AS Total_Tourists
                FROM tourism
                GROUP BY Country
                ORDER BY Total_Tourists DESC
                LIMIT 10
            """,

            "Average Attraction Ratings": """
                SELECT
                    Attraction,
                    ROUND(AVG(Rating), 2) AS Average_Rating
                FROM tourism
                GROUP BY Attraction
                ORDER BY Average_Rating DESC
            """,

            "Visiting Mode Analysis": """
                SELECT
                    VisitMode,
                    COUNT(*) AS Total_Transactions
                FROM tourism
                GROUP BY VisitMode
                ORDER BY Total_Transactions DESC
            """
        }

        selected_query = st.selectbox(
            "Select SQL Analysis",
            list(query_options.keys())
        )

        if st.button(
            "▶ Run SQL Analysis",
            use_container_width=True
        ):

            try:

                with sqlite3.connect(database_path) as connection:

                    result = pd.read_sql_query(
                        query_options[selected_query],
                        connection
                    )

                st.subheader("📊 Query Results")

                st.dataframe(
                    result,
                    use_container_width=True
                )

                st.success(
                    "SQL query executed successfully!"
                )

            except Exception as error:

                st.error(
                    f"SQL query failed: {error}"
                )

    else:

        st.error(
            "SQLite database not found. "
            "Please run notebooks/09_sql_database.py first."
        )


# =====================================================
# 13. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:10px;">

    <b>🌍 Tourism Experience Analytics</b>

    <br>

    Data Science | Machine Learning | Data Visualization

    <br>

    Built using Python, Pandas, Scikit-learn, Plotly and Streamlit

    </div>
    """,
    unsafe_allow_html=True
)
