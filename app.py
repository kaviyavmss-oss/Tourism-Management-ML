import re
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from database import (
    initialize_database,
    create_user,
    authenticate_user,
    get_user_by_id,
    update_user_profile,
    change_user_password,
)

from sentiment_engine import predict_sentiment

from forecasting_engine import (
    get_available_series,
    get_series_forecast_details,
    get_forecasting_overview,
)

from hotel_engine import (
    predict_cancellation,
    get_hotel_input_options,
    get_hotel_numeric_ranges,
    get_hotel_dataset_overview,
)

from chatbot_engine import (
    predict_chatbot_response,
    get_chatbot_overview,
    format_chatbot_response,
)

from routing_engine import calculate_shortest_route


# =========================================================
# 1. PAGE CONFIGURATION AND PATHS
# =========================================================

st.set_page_config(
    page_title="Tourism Explorer",
    page_icon="🌍",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
HERO_IMAGE_PATH = BASE_DIR / "assets" / "tourism_hero.png"

RECOMMENDATION_DATA_PATHS = [
    BASE_DIR / "datasets" / "recommendation" / "Tourism_Recommendation_Location_Corrected.csv",
    BASE_DIR / "datasets" / "recommendation" / "Corrected_Attraction_Details.csv",
]

SENTIMENT_DATA_PATH = (
    BASE_DIR
    / "datasets"
    / "sentiment"
    / "TripAdvisor_Sentiment_Preprocessed.csv"
)


# =========================================================
# 2. DATABASE AND SESSION INITIALIZATION
# =========================================================

initialize_database()

SESSION_DEFAULTS = {
    "authenticated": False,
    "user": None,
    "active_module": None,
    "selected_page": "Dashboard",
    "auth_choice": "Login",
    "sentiment_result": None,
    "recommendation_results": None,
    "recommendation_country": None,
    "hotel_result": None,
    "chatbot_messages": [],
    "routing_result": None,
}

for key, default_value in SESSION_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default_value


def reset_module_results():
    """Clear saved module results when the user logs out."""
    for key, default_value in SESSION_DEFAULTS.items():
        if key not in ("authenticated", "user", "active_module"):
            st.session_state[key] = default_value


# =========================================================
# 3. VALIDATION FUNCTIONS
# =========================================================

def validate_email(email):
    return bool(
        re.fullmatch(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            email.strip(),
        )
    )


def validate_phone(phone):
    cleaned_phone = re.sub(r"[\s-]", "", phone.strip())

    if cleaned_phone.startswith("+91"):
        digits = cleaned_phone[3:]
    elif cleaned_phone.startswith("91") and len(cleaned_phone) == 12:
        digits = cleaned_phone[2:]
    else:
        digits = cleaned_phone

    return bool(re.fullmatch(r"[6-9]\d{9}", digits))


def logout_user():
    st.session_state.authenticated = False
    st.session_state.user = None
    st.session_state.active_module = None
    st.session_state.selected_page = "Dashboard"
    reset_module_results()
    st.rerun()


# =========================================================
# 4. SHARED DATA HELPERS
# =========================================================

@st.cache_data
def load_sentiment_distribution(file_path):
    data = pd.read_csv(file_path)
    distribution = (
        data["Sentiment"]
        .value_counts()
        .reindex(["Positive", "Neutral", "Negative"], fill_value=0)
        .rename_axis("Sentiment")
        .reset_index(name="Number of Reviews")
    )
    return distribution


def normalise_column_name(column_name):
    return re.sub(r"[^a-z0-9]", "", str(column_name).lower())


def find_column(dataframe, possible_names):
    normalised = {
        normalise_column_name(column): column
        for column in dataframe.columns
    }

    for name in possible_names:
        match = normalised.get(normalise_column_name(name))
        if match is not None:
            return match

    return None


@st.cache_data
def load_country_attractions():
    """
    Load the corrected tourism data and prepare one row per attraction.
    Column aliases are supported because the corrected files may use
    slightly different names for the same information.
    """
    source_path = next(
        (path for path in RECOMMENDATION_DATA_PATHS if path.exists()),
        None,
    )

    if source_path is None:
        expected = "\n".join(str(path) for path in RECOMMENDATION_DATA_PATHS)
        raise FileNotFoundError(
            "The corrected tourism recommendation dataset was not found.\n"
            f"Checked these locations:\n{expected}"
        )

    data = pd.read_csv(source_path, low_memory=False)

    name_col = find_column(
        data,
        ["Attraction", "Attraction_Name", "AttractionName", "Name"],
    )
    country_col = find_column(
        data,
        ["Verified_Country", "Country", "Attraction_Country"],
    )
    city_col = find_column(
        data,
        ["Verified_City", "City", "Attraction_City", "AttractionCityName"],
    )
    region_col = find_column(
        data,
        ["Verified_Region", "Region", "Attraction_Region"],
    )
    category_col = find_column(
        data,
        ["Category", "Attraction_Type", "AttractionType", "Type", "AttractionTypeName"],
    )
    rating_col = find_column(
        data,
        ["Rating", "Average_Rating", "AverageRating"],
    )

    if name_col is None or country_col is None:
        raise ValueError(
            "The corrected dataset must contain attraction names and "
            "verified country information. Please check the column names "
            "in Tourism_Recommendation_Location_Corrected.csv."
        )

    work = pd.DataFrame()
    work["Attraction"] = data[name_col].astype("string").str.strip()
    work["Country"] = data[country_col].astype("string").str.strip()

    work["City"] = (
        data[city_col].astype("string").str.strip()
        if city_col
        else "Not available"
    )
    work["Region"] = (
        data[region_col].astype("string").str.strip()
        if region_col
        else "Not available"
    )
    work["Category"] = (
        data[category_col].astype("string").str.strip()
        if category_col
        else "Tourist Attraction"
    )

    if rating_col:
        work["Rating"] = pd.to_numeric(data[rating_col], errors="coerce")
    else:
        work["Rating"] = pd.NA

    work = work.dropna(subset=["Attraction", "Country"])
    work = work[
        (work["Attraction"] != "")
        & (work["Country"] != "")
        & (work["Attraction"].str.lower() != "nan")
        & (work["Country"].str.lower() != "nan")
    ].copy()

    # Aggregate repeated visitor records into one attraction entry.
    grouped = (
        work.groupby(
            ["Attraction", "Country"], as_index=False
        )
        .agg(
            Category=("Category", "first"),
            City=("City", "first"),
            Region=("Region", "first"),
            Average_Rating=("Rating", "mean"),
            Rating_Count=("Rating", "count"),
        )
    )

    grouped["Average_Rating"] = grouped["Average_Rating"].fillna(0.0)
    grouped["Rating_Count"] = grouped["Rating_Count"].astype(int)

    for column in ["Category", "City", "Region"]:
        grouped[column] = grouped[column].replace(
            {"<NA>": "Not available", "nan": "Not available", "": "Not available"}
        )

    return grouped


# =========================================================
# 5. MODULE DIRECTORY
# =========================================================

MODULES = {
    "recommendation": {
        "icon": "🧭",
        "image": "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?auto=format&fit=crop&w=900&q=85",
        "title": "Discover Places to Visit",
        "description": "Choose a country and explore its popular tourist attractions.",
        "purpose": "Find tourist attractions in a country and explore their locations and visitor ratings.",
        "algorithm": "Rating-Based Popularity Ranking (average rating and number of ratings)",
    },
    "sentiment": {
        "icon": "💬",
        "image": "https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=900&q=85",
        "title": "Understand Travel Reviews",
        "description": "Find out whether a travel review expresses a positive, neutral or negative opinion.",
        "purpose": "Enter a hotel or tourism review to understand the opinion expressed in it.",
        "algorithm": "TF-IDF + K-Nearest Neighbors (KNN) Classifier",
    },
    "forecasting": {
        "icon": "📈",
        "image": "https://images.unsplash.com/photo-1460925895917-afdab827c52f?auto=format&fit=crop&w=900&q=85",
        "title": "Explore Tourism Trends",
        "description": "View historical tourism patterns and an estimate for the following month.",
        "purpose": "Explore historical tourism data and view the estimated tourism value for the next month.",
        "algorithm": "K-Nearest Neighbors (KNN) Regression",
    },
    "hotel": {
        "icon": "🏨",
        "image": "https://images.unsplash.com/photo-1566073771259-6a8506099945?auto=format&fit=crop&w=900&q=85",
        "title": "Check Hotel Booking Risk",
        "description": "Enter booking details to estimate the possibility of cancellation.",
        "purpose": "Enter the details of a hotel booking to estimate whether it may be cancelled.",
        "algorithm": "K-Nearest Neighbors (KNN) Classifier",
    },
    "chatbot": {
        "icon": "🤖",
        "image": "https://images.unsplash.com/photo-1531482615713-2afd69097998?auto=format&fit=crop&w=900&q=85",
        "title": "Travel Assistant",
        "description": "Ask questions about flights, bookings, baggage and travel services.",
        "purpose": "Ask a travel-related question and receive a response from the travel assistant.",
        "algorithm": "TF-IDF + K-Nearest Neighbors (KNN) Intent Classification",
    },
    "routing": {
        "icon": "🗺️",
        "image": "https://images.unsplash.com/photo-1524666041070-9a8762d3fecb?auto=format&fit=crop&w=900&q=85",
        "title": "Find a Road Route",
        "description": "Explore a road route between selected locations in Chennai.",
        "purpose": "Choose two Chennai locations to calculate and view a road route between them.",
        "algorithm": "Dijkstra's Shortest Path Algorithm",
    },
}


# =========================================================
# 6. MODULE 1: COUNTRY-BASED TOURISM DISCOVERY
# =========================================================

def show_recommendation_module():
    st.subheader("🧭 Discover Tourist Attractions")
    st.write(
        "Select the country you plan to visit. The website will show "
        "tourist attractions available in that country, ordered using "
        "the visitor-rating information in the tourism dataset."
    )

    try:
        attractions = load_country_attractions()
    except Exception as error:
        st.error("The tourism places could not be loaded.")
        st.warning(str(error))
        return

    countries = sorted(
        attractions["Country"].dropna().astype(str).unique().tolist()
    )

    if not countries:
        st.warning("No country information is available in the tourism dataset.")
        return

    col1, col2 = st.columns([2, 1])

    with col1:
        selected_country = st.selectbox(
            "Which country would you like to explore?",
            options=countries,
            key="selected_recommendation_country",
        )

    with col2:
        max_places = int(
            attractions.groupby("Country")["Attraction"].nunique().max()
        )
        count_options = [n for n in [3, 5, 10, 15, 20, 30] if n <= max_places]
        if not count_options:
            count_options = [max_places]

        selected_count = st.selectbox(
            "How many places would you like to see?",
            options=count_options,
            index=min(1, len(count_options) - 1),
        )

    if st.button("✨ Show Tourist Attractions", use_container_width=True):
        country_places = attractions[
            attractions["Country"].str.casefold()
            == selected_country.casefold()
        ].copy()

        # Sort first by average rating, then by number of visitor ratings.
        country_places = country_places.sort_values(
            ["Average_Rating", "Rating_Count", "Attraction"],
            ascending=[False, False, True],
        ).head(selected_count).reset_index(drop=True)

        st.session_state.recommendation_results = country_places
        st.session_state.recommendation_country = selected_country

    results = st.session_state.recommendation_results
    result_country = st.session_state.recommendation_country

    if results is not None and result_country:
        st.divider()
        st.subheader(f"🌟 Places to Explore in {result_country}")

        if results.empty:
            st.info("No attractions were found for this country.")
            return

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric("Places Shown", len(results))
        available_ratings = results.loc[
            results["Average_Rating"] > 0, "Average_Rating"
        ]
        metric2.metric(
            "Average Visitor Rating",
            f"{available_ratings.mean():.2f} / 5"
            if not available_ratings.empty
            else "Not available",
        )
        metric3.metric(
            "Total Visitor Ratings",
            f"{int(results['Rating_Count'].sum()):,}",
        )

        st.caption(
            "The list is based on the available visitor ratings and records "
            "in the prepared dataset. Ratings are not a guarantee of your "
            "personal experience."
        )

        for index, place in results.iterrows():
            with st.container(border=True):
                st.markdown(f"### {index + 1}. {place['Attraction']}")
                left, right = st.columns([2, 1])

                with left:
                    st.write(f"**Type of place:** {place['Category']}")
                    st.write(f"**City:** {place['City']}")
                    st.write(f"**Region / State:** {place['Region']}")
                    st.write(f"**Country:** {place['Country']}")

                with right:
                    if place["Average_Rating"] > 0:
                        st.metric(
                            "Average Visitor Rating",
                            f"{place['Average_Rating']:.2f} / 5",
                        )
                    else:
                        st.metric("Average Visitor Rating", "Not available")
                    st.metric("Number of Ratings", f"{place['Rating_Count']:,}")

        st.divider()
        st.subheader("📋 Places at a Glance")

        display = results.rename(
            columns={
                "Attraction": "Tourist Attraction",
                "Category": "Type of Place",
                "City": "City",
                "Region": "Region / State",
                "Country": "Country",
                "Average_Rating": "Average Rating (out of 5)",
                "Rating_Count": "Number of Ratings",
            }
        )

        st.dataframe(
            display[
                [
                    "Tourist Attraction",
                    "Type of Place",
                    "City",
                    "Region / State",
                    "Country",
                    "Average Rating (out of 5)",
                    "Number of Ratings",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "⬇ Download These Tourist Places",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name=f"Tourist_Places_{result_country.replace(' ', '_')}.csv",
            mime="text/csv",
            use_container_width=True,
        )


# =========================================================
# 7. MODULE 2: TOURISM REVIEW ANALYSIS
# =========================================================

def show_sentiment_module():
    st.subheader("💬 Understand a Travel Review")
    st.write(
        "Paste a hotel, restaurant or tourist-place review. "
        "The website will identify whether the review expresses "
        "a positive, neutral or negative opinion."
    )

    review_text = st.text_area(
        "Enter the review",
        placeholder=(
            "Example: The hotel was amazing. The staff were friendly "
            "and the rooms were clean."
        ),
        height=150,
        key="sentiment_review_input",
    )

    if st.button("🔍 Analyse Review", use_container_width=True):
        if not review_text.strip():
            st.session_state.sentiment_result = None
            st.error("Please enter a review first.")
        else:
            try:
                result = predict_sentiment(review_text.strip())
                st.session_state.sentiment_result = {
                    "review": review_text.strip(),
                    "sentiment": result["sentiment"],
                    "probabilities": result["probabilities"],
                }
            except Exception:
                st.session_state.sentiment_result = None
                st.error("Sorry, the review could not be analysed. Please try again.")

    result = st.session_state.sentiment_result

    if result is not None:
        st.divider()
        st.subheader("Result")
        st.write("**Your review:**")
        st.write(result["review"])

        sentiment = result["sentiment"]
        if sentiment == "Positive":
            st.success("😊 This review expresses a positive opinion.")
        elif sentiment == "Negative":
            st.error("😞 This review expresses a negative opinion.")
        else:
            st.info("😐 This review expresses a neutral opinion.")

        probability_data = pd.DataFrame(
            {
                "Opinion": list(result["probabilities"].keys()),
                "Estimated likelihood (%)": [
                    float(value) * 100
                    for value in result["probabilities"].values()
                ],
            }
        ).set_index("Opinion")

        st.subheader("How the review was classified")
        st.bar_chart(probability_data, y="Estimated likelihood (%)")
        st.caption(
            "These percentages are estimates from the review analysis "
            "system; they are not guarantees."
        )

    st.divider()
    st.subheader("Tourism Reviews in the Dataset")

    if SENTIMENT_DATA_PATH.exists():
        try:
            distribution = load_sentiment_distribution(str(SENTIMENT_DATA_PATH))
            columns = st.columns(3)
            for column, row in zip(columns, distribution.to_dict("records")):
                column.metric(
                    f"{row['Sentiment']} Reviews",
                    f"{row['Number of Reviews']:,}",
                )

            st.bar_chart(
                distribution.set_index("Sentiment"),
                y="Number of Reviews",
            )
        except Exception:
            st.warning("The review summary is temporarily unavailable.")
    else:
        st.info("The review summary dataset is not available.")


# =========================================================
# 8. MODULE 3: TOURISM TRENDS AND FORECAST
# =========================================================

def show_forecasting_module():
    st.subheader("📈 Explore Tourism Trends")
    st.write(
        "Choose a tourism indicator to see its historical pattern "
        "and an estimate for the month after the latest recorded data."
    )

    try:
        overview = get_forecasting_overview()
        available_series = get_available_series()

        if available_series.empty:
            st.warning("No tourism indicators are available.")
            return

        col1, col2 = st.columns(2)
        col1.metric("Historical Records", f"{overview['total_records']:,}")
        col2.metric("Tourism Indicators", f"{overview['total_series']:,}")

        st.caption(
            f"Available historical period: "
            f"{overview['starting_date']:%B %Y} to "
            f"{overview['ending_date']:%B %Y}"
        )
        st.caption(
            "The dataset identifies these records using codes such as T1 and T2. "
            "They are displayed as Tourism Indicators because descriptive names "
            "for the individual codes are not available in the supplied data."
        )

        series_ids = available_series["series_id"].astype(int).tolist()
        series_names = dict(
            zip(
                available_series["series_id"].astype(int),
                available_series["series_name"].astype(str),
            )
        )

        def format_tourism_series(series_id):
            raw_name = str(series_names.get(series_id, "")).strip()
            # The source contains short codes such as T1, T2, etc.
            # No descriptive metadata is available to explain what each
            # code represents, so show a clear label without guessing.
            match = re.fullmatch(r"T\\s*(\\d+)", raw_name, flags=re.IGNORECASE)
            if match:
                return f"Tourism Indicator {int(match.group(1))} ({raw_name.upper()})"
            if raw_name and raw_name.lower() not in {"nan", "none"}:
                return raw_name
            return f"Tourism Indicator {series_id}"

        selected_series_id = st.selectbox(
            "Choose a tourism indicator",
            options=series_ids,
            format_func=format_tourism_series,
        )

        details = get_series_forecast_details(selected_series_id)
        history = details["history"].copy()
        forecast = details["forecast"]

        last_value = float(history.iloc[-1]["tourism_value"])
        predicted_value = float(forecast["predicted_value"])
        forecast_date = forecast["forecast_date"]
        last_date = details["last_historical_date"]

        st.divider()
        st.subheader("Estimated Tourism Value for the Following Month")

        c1, c2, c3 = st.columns(3)
        c1.metric("Latest Recorded Value", f"{last_value:,.2f}")
        c2.metric("Estimated Next Value", f"{predicted_value:,.2f}")
        c3.metric("Month of Estimate", forecast_date.strftime("%B %Y"))

        st.info(
            f"The estimated tourism value for {forecast_date.strftime('%B %Y')} "
            f"is **{predicted_value:,.2f}**."
        )
        st.caption(
            f"The latest historical observation is from "
            f"{last_date.strftime('%B %Y')}. This is an estimate, "
            "not a guaranteed visitor count."
        )

        st.divider()
        st.subheader("Historical Tourism Pattern")

        chart_data = history[["date", "tourism_value"]].copy()
        chart_data = chart_data.set_index("date")
        chart_data = chart_data.rename(
            columns={"tourism_value": "Recorded Tourism Value"}
        )
        st.line_chart(chart_data, use_container_width=True)

        with st.expander("View historical records"):
            st.dataframe(history, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇ Download Historical Records",
                data=history.to_csv(index=False).encode("utf-8"),
                file_name="Tourism_Historical_Records.csv",
                mime="text/csv",
                use_container_width=True,
            )

    except Exception:
        st.error(
            "Tourism trend information could not be displayed. "
            "Please check that the forecasting data and saved files "
            "are present in the project folders."
        )


# =========================================================
# 9. MODULE 4: HOTEL BOOKING CANCELLATION ESTIMATE
# =========================================================

def show_hotel_module():
    st.subheader("🏨 Check the Possibility of a Booking Cancellation")
    st.write(
        "Enter the booking details below to estimate whether "
        "a hotel reservation may be cancelled. Use the information "
        "provided when the booking was made."
    )

    try:
        overview = get_hotel_dataset_overview()
        input_information = get_hotel_input_options()
        categorical_options = input_information["categorical_options"]
        categorical_defaults = input_information["categorical_defaults"]
        get_hotel_numeric_ranges()
    except Exception as error:
        st.error(
            "Hotel booking information could not be loaded. "
            "Please check that the hotel data and saved model are available."
        )
        st.code(f"{type(error).__name__}: {error}", language="text")
        return

    st.subheader("Booking Data Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Bookings in Dataset", f"{overview['total_records']:,}")
    c2.metric("Bookings Not Cancelled", f"{overview['not_cancelled_bookings']:,}")
    c3.metric("Bookings Cancelled", f"{overview['cancelled_bookings']:,}")

    with st.form("hotel_booking_form"):
        st.markdown("#### 1. Hotel and arrival details")
        c1, c2, c3 = st.columns(3)

        with c1:
            hotel_options = categorical_options["hotel"]
            hotel = st.selectbox("Hotel", hotel_options)

        with c2:
            month_options = categorical_options["arrival_date_month"]
            month_default = (
                "January"
                if "January" in month_options
                else categorical_defaults["arrival_date_month"]
            )
            arrival_month = st.selectbox(
                "Month of arrival",
                month_options,
                index=month_options.index(month_default),
            )

        with c3:
            country_options = categorical_options["country"]
            country = st.selectbox(
                "Guest's country",
                country_options,
                index=country_options.index(categorical_defaults["country"]),
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            lead_time = st.number_input(
                "Days between booking and arrival",
                min_value=0,
                max_value=737,
                value=30,
                help="For example, enter 30 if the booking was made 30 days before arrival.",
            )
        with c2:
            arrival_week = st.number_input(
                "Week of the year when guest arrives",
                min_value=1,
                max_value=53,
                value=27,
            )
        with c3:
            arrival_day = st.number_input(
                "Day of the month when guest arrives",
                min_value=1,
                max_value=31,
                value=15,
            )

        st.markdown("#### 2. Guests and length of stay")
        c1, c2, c3 = st.columns(3)
        with c1:
            adults = st.number_input("Number of adults", 0, 55, 2)
        with c2:
            children = st.number_input("Number of children", 0, 10, 0)
        with c3:
            babies = st.number_input("Number of babies", 0, 10, 0)

        c1, c2 = st.columns(2)
        with c1:
            weekend_nights = st.number_input(
                "Nights staying over a weekend", 0, 19, 1
            )
        with c2:
            week_nights = st.number_input(
                "Nights staying on weekdays", 0, 50, 2
            )

        total_guests = adults + children + babies
        total_nights = weekend_nights + week_nights
        st.caption(f"Total guests: {total_guests} | Total nights: {total_nights}")

        st.markdown("#### 3. Meal and booking details")
        c1, c2 = st.columns(2)
        with c1:
            meal_options = categorical_options["meal"]
            meal = st.selectbox(
                "Meal arrangement",
                meal_options,
                index=meal_options.index(categorical_defaults["meal"]),
            )
        with c2:
            market_options = categorical_options["market_segment"]
            market_segment = st.selectbox(
                "How the booking was made",
                market_options,
                index=market_options.index(categorical_defaults["market_segment"]),
            )

        c1, c2 = st.columns(2)
        with c1:
            channel_options = categorical_options["distribution_channel"]
            distribution_channel = st.selectbox(
                "Booking channel",
                channel_options,
                index=channel_options.index(categorical_defaults["distribution_channel"]),
            )
        with c2:
            customer_options = categorical_options["customer_type"]
            customer_type = st.selectbox(
                "Type of customer",
                customer_options,
                index=customer_options.index(categorical_defaults["customer_type"]),
            )

        st.markdown("#### 4. Room and payment details")
        c1, c2, c3 = st.columns(3)
        with c1:
            reserved_options = categorical_options["reserved_room_type"]
            reserved_room = st.selectbox(
                "Room type reserved",
                reserved_options,
                index=reserved_options.index(categorical_defaults["reserved_room_type"]),
            )
        with c2:
            assigned_options = categorical_options["assigned_room_type"]
            assigned_room = st.selectbox(
                "Room type assigned by hotel",
                assigned_options,
                index=assigned_options.index(categorical_defaults["assigned_room_type"]),
            )
        with c3:
            deposit_options = categorical_options["deposit_type"]
            deposit_type = st.selectbox(
                "Deposit / payment arrangement",
                deposit_options,
                index=deposit_options.index(categorical_defaults["deposit_type"]),
            )

        st.markdown("#### 5. Previous booking history")
        c1, c2, c3 = st.columns(3)
        with c1:
            is_repeated_guest = st.checkbox("Has this guest stayed before?")
        with c2:
            previous_cancellations = st.number_input(
                "Previous bookings cancelled", 0, 26, 0
            )
        with c3:
            previous_bookings = st.number_input(
                "Previous bookings completed", 0, 72, 0
            )

        c1, c2 = st.columns(2)
        with c1:
            booking_changes = st.number_input(
                "Changes made to this booking", 0, 20, 0
            )
        with c2:
            waiting_days = st.number_input(
                "Days spent on the waiting list", 0, 391, 0
            )

        st.markdown("#### 6. Price and special requests")
        c1, c2, c3 = st.columns(3)
        with c1:
            adr = st.number_input(
                "Average room price per night",
                min_value=-6.38,
                max_value=5400.0,
                value=91.0,
                step=1.0,
                help="Enter the average daily room rate used for this booking.",
            )
        with c2:
            parking_spaces = st.number_input(
                "Car parking spaces requested", 0, 8, 0
            )
        with c3:
            special_requests = st.number_input(
                "Number of special requests", 0, 5, 0
            )

        submit_booking = st.form_submit_button(
            "🔍 Estimate Cancellation Possibility",
            use_container_width=True,
        )

    if submit_booking:
        booking_input = {
            "hotel": hotel,
            "lead_time": lead_time,
            "arrival_date_month": arrival_month,
            "arrival_date_week_number": arrival_week,
            "arrival_date_day_of_month": arrival_day,
            "stays_in_weekend_nights": weekend_nights,
            "stays_in_week_nights": week_nights,
            "adults": adults,
            "children": children,
            "babies": babies,
            "meal": meal,
            "country": country,
            "market_segment": market_segment,
            "distribution_channel": distribution_channel,
            "is_repeated_guest": int(is_repeated_guest),
            "previous_cancellations": previous_cancellations,
            "previous_bookings_not_canceled": previous_bookings,
            "reserved_room_type": reserved_room,
            "assigned_room_type": assigned_room,
            "booking_changes": booking_changes,
            "deposit_type": deposit_type,
            "days_in_waiting_list": waiting_days,
            "customer_type": customer_type,
            "adr": adr,
            "required_car_parking_spaces": parking_spaces,
            "total_of_special_requests": special_requests,
            "total_guests": total_guests,
            "total_nights": total_nights,
        }

        try:
            prediction = predict_cancellation(booking_input)
            st.session_state.hotel_result = {
                "booking": booking_input,
                "result": prediction,
            }
        except Exception as error:
            st.session_state.hotel_result = None
            st.error(
                "The hotel cancellation prediction failed. "
                "The technical error is shown below so it can be diagnosed."
            )
            st.code(f"{type(error).__name__}: {error}", language="text")

    saved = st.session_state.hotel_result
    if saved is not None:
        result = saved["result"]
        st.divider()
        st.subheader("Booking Check Result")

        if result["prediction"] == 1:
            st.warning(
                "⚠️ The system estimates that this booking has a "
                "higher possibility of being cancelled."
            )
        else:
            st.success(
                "✅ The system estimates that this booking is more "
                "likely to remain active."
            )

        c1, c2 = st.columns(2)
        c1.metric(
            "Estimated cancellation possibility",
            f"{result['cancellation_probability'] * 100:.2f}%",
        )
        c2.metric(
            "Estimated possibility of staying active",
            f"{result['non_cancellation_probability'] * 100:.2f}%",
        )

        probability_data = pd.DataFrame(
            {
                "Booking outcome": ["Likely to remain active", "May be cancelled"],
                "Estimated likelihood (%)": [
                    result["non_cancellation_probability"] * 100,
                    result["cancellation_probability"] * 100,
                ],
            }
        ).set_index("Booking outcome")

        st.bar_chart(probability_data, y="Estimated likelihood (%)")
        st.caption(
            "This is an estimate based on patterns in historical bookings. "
            "It cannot guarantee whether a real booking will be cancelled."
        )

        with st.expander("View the booking details you entered"):
            booking_display = pd.DataFrame(
                list(saved["booking"].items()),
                columns=["Booking detail", "Entered value"],
            )
            st.dataframe(booking_display, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇ Download Booking Check",
                data=booking_display.to_csv(index=False).encode("utf-8"),
                file_name="Hotel_Booking_Check.csv",
                mime="text/csv",
                use_container_width=True,
            )


# =========================================================
# 10. MODULE 5: TRAVEL ASSISTANT
# =========================================================

def show_chatbot_module():
    st.subheader("🤖 Travel Assistant")
    st.write(
        "Ask a question about flights, booking changes, cancellations, "
        "baggage allowance, flight status or travel services."
    )

    try:
        overview = get_chatbot_overview()
        c1, c2 = st.columns(2)
        c1.metric("Travel Help Examples Available", f"{overview['total_records']:,}")
        c2.metric("Topics Covered", overview["total_categories"])
    except Exception:
        pass

    st.divider()
    st.subheader("Try asking")

    sample_questions = [
        "I want to book a flight.",
        "Can you help me cancel my flight?",
        "What is my baggage allowance?",
        "I want to check my flight status.",
        "I need to speak to a human agent.",
    ]

    columns = st.columns(2)
    for index, question in enumerate(sample_questions):
        with columns[index % 2]:
            if st.button(
                question,
                key=f"chat_sample_{index}",
                use_container_width=True,
            ):
                try:
                    result = predict_chatbot_response(question)
                    answer = format_chatbot_response(result["response"])
                    st.session_state.chatbot_messages.extend(
                        [
                            {"role": "user", "content": question},
                            {"role": "assistant", "content": answer},
                        ]
                    )
                except Exception:
                    st.error("The travel assistant could not process that question.")
                st.rerun()

    st.divider()
    st.subheader("Your conversation")

    if st.session_state.chatbot_messages:
        for message in st.session_state.chatbot_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    else:
        st.info(
            "Your conversation will appear here. Choose a sample question "
            "or type your own question below."
        )

    user_message = st.chat_input("Type your travel question...")
    if user_message and user_message.strip():
        try:
            result = predict_chatbot_response(user_message.strip())
            answer = format_chatbot_response(result["response"])
            st.session_state.chatbot_messages.extend(
                [
                    {"role": "user", "content": user_message.strip()},
                    {"role": "assistant", "content": answer},
                ]
            )
            st.rerun()
        except Exception:
            st.error("The travel assistant could not process your message. Please try again.")

    if st.session_state.chatbot_messages:
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.chatbot_messages = []
            st.rerun()

    st.caption(
        "The travel assistant provides prepared guidance based on the "
        "topics available in this project. It does not make live airline "
        "reservations or access private booking records."
    )


# =========================================================
# 11. MODULE 6: CHENNAI ROUTE FINDER
# =========================================================

def show_routing_module():
    st.subheader("🗺️ Find a Road Route in Chennai")
    st.write(
        "Choose a starting place and a destination. The website will "
        "calculate a road route using the prepared Chennai road network "
        "and display it on an interactive map."
    )

    # These are convenient sample landmarks within the prepared Chennai area.
    landmarks = {
        "Chennai Central Railway Station": (13.0827, 80.2707),
        "Marina Beach": (13.0500, 80.2824),
        "Egmore Railway Station": (13.0785, 80.2609),
        "Kapaleeshwarar Temple": (13.0338, 80.2697),
        "Government Museum, Egmore": (13.0694, 80.2574),
    }

    with st.form("routing_form"):
        c1, c2 = st.columns(2)
        with c1:
            start_name = st.selectbox(
                "Where are you starting?",
                list(landmarks.keys()),
                index=0,
            )
        with c2:
            end_name = st.selectbox(
                "Where would you like to go?",
                list(landmarks.keys()),
                index=1,
            )

        st.caption(
            "The locations above are sample Chennai landmarks. "
            "The route is calculated from the nearest road points."
        )

        calculate = st.form_submit_button(
            "🧭 Find Road Route",
            use_container_width=True,
        )

    if calculate:
        if start_name == end_name:
            st.warning("Please choose two different locations.")
        else:
            start_latitude, start_longitude = landmarks[start_name]
            end_latitude, end_longitude = landmarks[end_name]

            try:
                with st.spinner("Finding a route between these locations..."):
                    result = calculate_shortest_route(
                        start_latitude,
                        start_longitude,
                        end_latitude,
                        end_longitude,
                    )

                if result.get("success"):
                    result["start_name"] = start_name
                    result["end_name"] = end_name
                    st.session_state.routing_result = result
                else:
                    st.session_state.routing_result = None
                    st.error(result.get("message", "No route was found."))
            except Exception:
                st.session_state.routing_result = None
                st.error(
                    "The route could not be calculated. Please try another "
                    "pair of locations."
                )

    saved_route = st.session_state.routing_result

    if saved_route is not None:
        st.divider()
        st.subheader("Your Route")

        c1, c2, c3 = st.columns(3)
        c1.metric("Starting point", saved_route.get("start_name", "Selected place"))
        c2.metric("Destination", saved_route.get("end_name", "Selected place"))
        c3.metric("Road distance", f"{saved_route['distance_km']:.2f} km")

        st.success(
            f"The calculated road route is approximately "
            f"{saved_route['distance_km']:.2f} km."
        )

        route_data = saved_route["route"]
        start_node = saved_route["start_node"]
        end_node = saved_route["end_node"]

        if (
            isinstance(route_data, pd.DataFrame)
            and not route_data.empty
            and {"latitude", "longitude"}.issubset(route_data.columns)
        ):
            route_coordinates = route_data[
                ["latitude", "longitude"]
            ].astype(float).values.tolist()

            route_map = folium.Map(
                location=route_coordinates[len(route_coordinates) // 2],
                zoom_start=13,
                tiles="OpenStreetMap",
            )

            folium.PolyLine(
                route_coordinates,
                color="blue",
                weight=5,
                opacity=0.85,
                tooltip=f"Road route: {saved_route['distance_km']:.2f} km",
            ).add_to(route_map)

            folium.Marker(
                [start_node["latitude"], start_node["longitude"]],
                tooltip=f"Start: {saved_route.get('start_name', 'Starting point')}",
                popup=saved_route.get("start_name", "Starting point"),
                icon=folium.Icon(color="green", icon="play"),
            ).add_to(route_map)

            folium.Marker(
                [end_node["latitude"], end_node["longitude"]],
                tooltip=f"Destination: {saved_route.get('end_name', 'Destination')}",
                popup=saved_route.get("end_name", "Destination"),
                icon=folium.Icon(color="red", icon="flag"),
            ).add_to(route_map)

            route_map.fit_bounds(route_coordinates)
            st_folium(
                route_map,
                width=None,
                height=520,
                key="chennai_route_map",
            )

            with st.expander("View route points"):
                st.write(
                    f"The route contains {len(route_data):,} road points."
                )
                st.dataframe(
                    route_data,
                    use_container_width=True,
                    hide_index=True,
                )
                st.download_button(
                    "⬇ Download Route Details",
                    data=route_data.to_csv(index=False).encode("utf-8"),
                    file_name="Chennai_Road_Route.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        st.caption(
            "This route is based on road distance in the prepared Chennai "
            "road network. It does not include live traffic, road closures, "
            "travel-time estimates or turn-by-turn navigation."
        )


# =========================================================
# FIXED BOTTOM NAVIGATION STYLING
# =========================================================

st.markdown(
    """
    <style>
    /* Keep the bottom navigation visible while the page scrolls. */
    .st-key-fixed_bottom_nav {
        position: fixed;
        left: 50%;
        bottom: 0.8rem;
        transform: translateX(-50%);
        width: min(760px, calc(100vw - 2rem));
        z-index: 999999;
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.35);
        border-radius: 18px;
        padding: 0.65rem 1rem 0.2rem 1rem;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.22);
        backdrop-filter: blur(14px);
    }
    .st-key-fixed_bottom_nav [data-testid="stButton"] button {
        min-height: 2.7rem;
        border-radius: 12px;
        font-weight: 600;
    }
    [data-testid="stAppViewBlockContainer"] {
        padding-bottom: 6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 12. APPLICATION HEADER
# =========================================================

header_left, header_right = st.columns([0.76, 0.24], vertical_alignment="center")
with header_left:
    st.title("🌍 Tourism Explorer")
    st.caption(
        "Discover places, understand travel reviews, explore tourism trends "
        "and get helpful travel information."
    )
with header_right:
    if st.session_state.authenticated and st.session_state.user:
        st.markdown(
            f"<div style='text-align:right; padding-top:10px; font-weight:600;'>"
            f"👤 {st.session_state.user.get('full_name', 'User')}</div>",
            unsafe_allow_html=True,
        )
        if st.button("Logout", key="header_logout", use_container_width=True):
            logout_user()
    else:
        if st.button("Login", key="header_login", use_container_width=True):
            st.session_state.auth_choice = "Login"
            st.rerun()


# =========================================================
# 13. DATASET MANAGEMENT AND MODEL ANALYTICS
# =========================================================

def show_dataset_management_page():
    st.title("🗂️ Dataset Management")
    st.write("Upload a CSV or Excel dataset to inspect it and explore its contents.")
    st.info("Uploaded files are analysed in this session only. They do not replace project datasets or automatically retrain models.")

    uploaded_file = st.file_uploader(
        "Choose a dataset", type=["csv", "xlsx", "xls"],
        help="Supported formats: CSV and Excel (.xlsx, .xls).",
        key="dashboard_dataset_upload",
    )

    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                data = pd.read_csv(uploaded_file, low_memory=False)
            else:
                data = pd.read_excel(uploaded_file)

            st.success(f"Loaded {uploaded_file.name} successfully.")
            metric_cols = st.columns(4)
            metric_cols[0].metric("Rows", f"{data.shape[0]:,}")
            metric_cols[1].metric("Columns", f"{data.shape[1]:,}")
            metric_cols[2].metric("Missing cells", f"{int(data.isna().sum().sum()):,}")
            metric_cols[3].metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")

            with st.expander("Dataset preview", expanded=True):
                st.dataframe(data.head(100), use_container_width=True)
            with st.expander("Column information"):
                info = pd.DataFrame({
                    "Column": data.columns.astype(str),
                    "Data type": [str(x) for x in data.dtypes],
                    "Missing values": data.isna().sum().values,
                    "Missing (%)": (data.isna().mean().values * 100).round(2),
                    "Unique values": data.nunique(dropna=True).values,
                })
                st.dataframe(info, use_container_width=True)

            st.subheader("Quick visual analysis")
            numeric_columns = data.select_dtypes(include="number").columns.tolist()
            if numeric_columns:
                selected_numeric = st.selectbox("Choose a numeric column", numeric_columns, key="upload_numeric_column")
                st.bar_chart(data[selected_numeric].dropna().value_counts().sort_index().head(30))
            else:
                st.caption("No numeric columns were found for a numeric chart.")

            categorical_columns = data.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
            if categorical_columns:
                selected_category = st.selectbox("Choose a category column", categorical_columns, key="upload_category_column")
                category_counts = data[selected_category].astype("string").fillna("Missing").value_counts().head(15)
                st.bar_chart(category_counts)

            st.download_button(
                "Download uploaded dataset",
                data=data.to_csv(index=False).encode("utf-8"),
                file_name=f"inspected_{Path(uploaded_file.name).stem}.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Unable to read this file: {exc}")
            st.caption("Check that the file is a valid CSV or Excel workbook and try again.")

    st.divider()
    st.subheader("Project datasets available on this installation")
    dataset_paths = {
        "Recommendation": BASE_DIR / "datasets/recommendation/Tourism_Recommendation_Location_Corrected.csv",
        "Sentiment": BASE_DIR / "datasets/sentiment/TripAdvisor_Sentiment_Preprocessed.csv",
        "Forecasting": BASE_DIR / "datasets/forecasting/Tourism_Monthly_Preprocessed.csv",
        "Hotel booking": BASE_DIR / "datasets/hotel/Hotel_Booking_Preprocessed.csv",
        "Travel chatbot": BASE_DIR / "datasets/chatbot/Travel_Chatbot_Preprocessed.csv",
        "Chennai routing nodes": BASE_DIR / "datasets/routing/Chennai_Routing_Node_Index.csv",
    }
    rows = []
    for label, path in dataset_paths.items():
        if path.exists():
            try:
                frame = pd.read_csv(path, nrows=5, low_memory=False)
                rows.append({"Dataset": label, "Status": "Available", "Columns": len(frame.columns), "File": path.name})
            except Exception:
                rows.append({"Dataset": label, "Status": "Found – could not preview", "Columns": "—", "File": path.name})
        else:
            rows.append({"Dataset": label, "Status": "Not found in deployment", "Columns": "—", "File": path.name})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def show_model_analytics_page():
    st.title("📊 Model Analytics")
    st.write("Evaluation reports and visualizations generated during model development.")
    st.caption("Only saved evaluation results are displayed here. A prediction probability is not the same as model accuracy.")

    report_paths = {
        "Sentiment Analysis": BASE_DIR / "reports/sentiment/KNN_Evaluation_Results.csv",
        "Tourism Forecasting": BASE_DIR / "reports/forecasting/KNN_Evaluation_Summary.csv",
        "Hotel Cancellation": BASE_DIR / "reports/hotel/KNN_Evaluation_Results.csv",
        "Travel Chatbot": BASE_DIR / "reports/chatbot/KNN_Evaluation_Results.csv",
    }
    available = [(name, path) for name, path in report_paths.items() if path.exists()]
    if not available:
        st.warning("No saved model evaluation reports were found in the reports folder.")
    else:
        for name, path in available:
            with st.expander(name, expanded=True):
                try:
                    report = pd.read_csv(path)
                    st.dataframe(report, use_container_width=True)
                    numeric = report.select_dtypes(include="number").columns.tolist()
                    if numeric and len(report) > 0:
                        label_col = report.columns[0]
                        if label_col not in numeric:
                            chart_data = report.set_index(label_col)[numeric]
                            if not chart_data.empty:
                                st.bar_chart(chart_data)
                        elif len(numeric) == 1:
                            st.bar_chart(report[numeric[0]])
                    st.download_button(
                        f"Download {name} report",
                        data=report.to_csv(index=False).encode("utf-8"),
                        file_name=path.name, mime="text/csv",
                        key=f"download_{name.replace(' ', '_')}",
                    )
                except Exception as exc:
                    st.error(f"Could not read this report: {exc}")

    st.divider()
    st.subheader("Saved model visualizations")
    image_paths = [
        ("Sentiment confusion matrix", BASE_DIR / "visualizations/sentiment/KNN_Confusion_Matrix.png"),
        ("Sentiment ROC curve", BASE_DIR / "visualizations/sentiment/KNN_ROC_Curve.png"),
        ("Hotel confusion matrix", BASE_DIR / "visualizations/hotel/KNN_Hotel_Confusion_Matrix.png"),
        ("Hotel ROC curve", BASE_DIR / "visualizations/hotel/KNN_Hotel_ROC_Curve.png"),
    ]
    existing_images = [(label, path) for label, path in image_paths if path.exists()]
    if existing_images:
        for label, path in existing_images:
            st.markdown(f"**{label}**")
            st.image(str(path), use_container_width=True)
    else:
        st.info("No saved confusion-matrix or ROC images were found in the visualizations folders.")

    forecast_report = BASE_DIR / "reports/forecasting/KNN_Evaluation_Summary.csv"
    if forecast_report.exists():
        st.subheader("Forecasting evaluation")
        try:
            forecast_metrics = pd.read_csv(forecast_report)
            st.dataframe(forecast_metrics, use_container_width=True)
            st.caption("Forecasting errors such as MAE and RMSE are measured in the target tourism-value units; they are not classification accuracy percentages.")
        except Exception as exc:
            st.warning(f"Forecasting report could not be loaded: {exc}")



# =========================================================
# 13. LOGIN AND REGISTRATION
# =========================================================

if not st.session_state.authenticated:
    st.divider()

    selected_page = st.radio(
        "Choose an option",
        ["Login", "Create Account"],
        horizontal=True,
        key="auth_choice",
    )

    if selected_page == "Login":
        st.header("🔐 Login to Your Account")
        st.write("Enter your registered email address and password.")

        with st.form("login_form"):
            email = st.text_input("Email Address")
            password = st.text_input("Password", type="password")
            login_button = st.form_submit_button(
                "Login",
                use_container_width=True,
            )

        if login_button:
            if not email.strip() or not password:
                st.error("Please enter your email address and password.")
            else:
                logged_in_user = authenticate_user(email, password)
                if logged_in_user:
                    st.session_state.authenticated = True
                    st.session_state.user = logged_in_user
                    st.session_state.active_module = None
                    st.session_state.selected_page = "Dashboard"
                    reset_module_results()
                    st.rerun()
                else:
                    st.error("The email address or password is incorrect.")

    else:
        st.header("📝 Create Your Account")
        st.write("Create an account to access all tourism services.")

        with st.form("registration_form"):
            full_name = st.text_input("Full Name")
            age = st.text_input("Age")
            phone = st.text_input("Phone Number")
            email = st.text_input("Email Address")
            password = st.text_input("Password", type="password")
            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
            )
            register_button = st.form_submit_button(
                "Create Account",
                use_container_width=True,
            )

        if register_button:
            if not all(
                [
                    full_name.strip(),
                    age.strip(),
                    phone.strip(),
                    email.strip(),
                    password,
                    confirm_password,
                ]
            ):
                st.error("Please fill in all fields.")
            elif len(full_name.strip()) < 2:
                st.error("Please enter a valid name.")
            elif not age.strip().isdigit():
                st.error("Age must be a number.")
            elif not 13 <= int(age) <= 120:
                st.error("Age must be between 13 and 120.")
            elif not validate_phone(phone):
                st.error("Enter a valid Indian mobile number.")
            elif not validate_email(email):
                st.error("Enter a valid email address.")
            elif len(password) < 8:
                st.error("Password must contain at least 8 characters.")
            elif password != confirm_password:
                st.error("The passwords do not match.")
            else:
                success, message = create_user(
                    full_name,
                    int(age),
                    phone,
                    email,
                    password,
                )
                if success:
                    st.success(message)
                    st.info("Your account is ready. Select Login to continue.")
                else:
                    st.error(message)


# =========================================================
# 14. LOGGED-IN APPLICATION
# =========================================================

else:
    stored_user = st.session_state.user
    user_id = stored_user["user_id"]
    user = get_user_by_id(user_id)

    if user is None:
        st.error("Your account could not be found. Please log in again.")
        logout_user()
    else:
        st.session_state.user = {
            "user_id": user["user_id"],
            "full_name": user["full_name"],
            "age": user["age"],
            "phone": user["phone"],
            "email": user["email"],
        }

        # Dashboard and profile navigation is placed at the bottom of the page.
        if "selected_page" not in st.session_state:
            st.session_state.selected_page = "Dashboard"
        selected_page = st.session_state.selected_page

        if selected_page == "Dashboard":
            active_module = st.session_state.active_module

            if active_module is not None:
                module = MODULES[active_module]
                st.header(f"{module['icon']} {module['title']}")
                st.caption(f"**Algorithm used:** {module['algorithm']}")
                st.write(module["purpose"])

                if active_module == "recommendation":
                    show_recommendation_module()
                elif active_module == "sentiment":
                    show_sentiment_module()
                elif active_module == "forecasting":
                    show_forecasting_module()
                elif active_module == "hotel":
                    show_hotel_module()
                elif active_module == "chatbot":
                    show_chatbot_module()
                elif active_module == "routing":
                    show_routing_module()

                if st.button("⬅ Back to Dashboard"):
                    st.session_state.active_module = None
                    st.rerun()

            else:
                # Compact hero section: welcoming text beside a richer travel image.
                hero_text, hero_visual = st.columns(
                    [1.05, 1.2],
                    vertical_alignment="center",
                )

                with hero_text:
                    st.markdown("**YOUR SMART TRAVEL COMPANION**")
                    st.title(f"Welcome, {user['full_name']}! 👋")
                    st.subheader("Explore more. Travel smarter.")
                    st.write(
                        "Discover destinations, understand traveller opinions "
                        "and make smarter travel decisions with machine learning."
                    )
                    st.caption(
                        "🌍 Discover places  ·  📊 Explore insights  ·  🧭 Plan journeys"
                    )

                with hero_visual:
                    if HERO_IMAGE_PATH.exists():
                        st.image(
                            str(HERO_IMAGE_PATH),
                            use_container_width=True,
                        )
                    else:
                        st.warning(
                            "Hero image not found. Please keep the assets folder "
                            "next to app.py."
                        )

                stat_cols = st.columns(4)
                stat_cols[0].metric("Tourism services", "6")
                stat_cols[1].metric("Recommendation locations", "30")
                stat_cols[2].metric("Forecasting series", "366")
                stat_cols[3].metric("Route coverage", "Chennai")

                st.subheader("Explore Your Tourism Services")
                st.write(
                    "Choose a service below to discover tourist attractions, "
                    "understand reviews, explore tourism trends, check hotel "
                    "bookings, ask travel questions or find a road route."
                )

                st.divider()
                module_items = list(MODULES.items())

                # Three-column cards with a separate image for each ML module.
                for row_number in range(0, len(module_items), 3):
                    columns = st.columns(3, gap="large")
                    for column, (module_id, module) in zip(
                        columns,
                        module_items[row_number : row_number + 3],
                    ):
                        with column:
                            with st.container(border=True):
                                st.image(
                                    module["image"],
                                    width=420,
                                )
                                st.markdown(
                                    f"### {module['icon']} {module['title']}"
                                )
                                st.caption(
                                    f"**Algorithm used:** {module['algorithm']}"
                                )
                                st.write(module["description"])
                                if st.button(
                                    "Explore →",
                                    key=f"open_{module_id}",
                                    use_container_width=True,
                                ):
                                    st.session_state.active_module = module_id
                                    st.rerun()

                st.divider()
                st.subheader("About Tourism Explorer")
                st.write(
                    "Tourism Explorer brings together six useful services "
                    "for travellers: discovering places by country, "
                    "understanding travel reviews, exploring tourism trends, "
                    "checking hotel booking cancellation possibilities, "
                    "getting travel assistance and finding road routes in Chennai."
                )

        elif selected_page == "Dataset Management":
            show_dataset_management_page()

        elif selected_page == "Model Analytics":
            show_model_analytics_page()

        elif selected_page == "My Profile":
            st.title("👤 My Profile")
            st.write("View and manage your account information.")

            st.subheader("Personal Information")
            st.write("**Full Name:**", user["full_name"])
            st.write("**Age:**", user["age"])
            st.write("**Phone Number:**", user["phone"])
            st.write("**Email Address:**", user["email"])
            st.write("**Account Created:**", user["created_at"])

            st.divider()
            st.subheader("✏️ Edit Profile")

            with st.form("edit_profile_form"):
                new_name = st.text_input(
                    "Full Name",
                    value=user["full_name"],
                )
                new_age = st.text_input("Age", value=str(user["age"]))
                new_phone = st.text_input(
                    "Phone Number",
                    value=user["phone"],
                )
                new_email = st.text_input(
                    "Email Address",
                    value=user["email"],
                )
                update_button = st.form_submit_button(
                    "Save Changes",
                    use_container_width=True,
                )

            if update_button:
                if not all(
                    [
                        new_name.strip(),
                        new_age.strip(),
                        new_phone.strip(),
                        new_email.strip(),
                    ]
                ):
                    st.error("Please fill in all fields.")
                elif len(new_name.strip()) < 2:
                    st.error("Enter a valid name.")
                elif not new_age.strip().isdigit():
                    st.error("Age must be a number.")
                elif not 13 <= int(new_age) <= 120:
                    st.error("Age must be between 13 and 120.")
                elif not validate_phone(new_phone):
                    st.error("Enter a valid Indian mobile number.")
                elif not validate_email(new_email):
                    st.error("Enter a valid email address.")
                else:
                    success, message = update_user_profile(
                        user_id,
                        new_name,
                        int(new_age),
                        new_phone,
                        new_email,
                    )
                    if success:
                        st.success(message)
                        st.rerun()
                    else:
                        st.error(message)

            st.divider()
            st.subheader("🔐 Change Password")

            with st.form("change_password_form"):
                current_password = st.text_input(
                    "Current Password",
                    type="password",
                )
                new_password = st.text_input(
                    "New Password",
                    type="password",
                )
                confirm_new_password = st.text_input(
                    "Confirm New Password",
                    type="password",
                )
                change_button = st.form_submit_button(
                    "Change Password",
                    use_container_width=True,
                )

            if change_button:
                if not all(
                    [
                        current_password,
                        new_password,
                        confirm_new_password,
                    ]
                ):
                    st.error("Please fill in all password fields.")
                elif len(new_password) < 8:
                    st.error("New password must contain at least 8 characters.")
                elif new_password != confirm_new_password:
                    st.error("The new passwords do not match.")
                elif current_password == new_password:
                    st.error("The new password must differ from the current password.")
                else:
                    success, message = change_user_password(
                        user_id,
                        current_password,
                        new_password,
                    )
                    if success:
                        st.success(message)
                    else:
                        st.error(message)

        # Fixed navigation stays at the bottom of the browser viewport while scrolling.
        with st.container(key="fixed_bottom_nav"):
            nav_dashboard, nav_datasets, nav_analytics, nav_profile = st.columns(4)
            nav_items = [
                (nav_dashboard, "🏠 Dashboard", "Dashboard", "bottom_dashboard"),
                (nav_datasets, "🗂️ Datasets", "Dataset Management", "bottom_datasets"),
                (nav_analytics, "📊 Model Analytics", "Model Analytics", "bottom_analytics"),
                (nav_profile, "👤 My Profile", "My Profile", "bottom_profile"),
            ]
            for nav_column, label, page_name, button_key in nav_items:
                with nav_column:
                    if st.button(
                        label, key=button_key, use_container_width=True,
                        type="primary" if selected_page == page_name else "secondary",
                    ):
                        st.session_state.selected_page = page_name
                        st.session_state.active_module = None
                        st.rerun()



# =========================================================
# 15. FOOTER
# =========================================================

st.divider()
st.caption("Tourism Explorer | Tourism Management System | 2026")
