import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="User Behavior Dashboard", layout="wide")
st.title("📊 Dashboard Phân Tích Hành Vi & Giữ Chân Khách Hàng")


# 1. Load và làm sạch dữ liệu
@st.cache_data
def load_data():
    df = pd.read_csv("online_retail_II.csv.gz")
    df = df.rename(
        columns={
            "Customer ID": "user_id",
            "InvoiceDate": "event_time",
            "Invoice": "invoice",
            "Quantity": "quantity",
            "Price": "price",
        }
    )
    df = df.dropna(subset=["user_id"])
    df["user_id"] = df["user_id"].astype(int)
    df = df[~df["invoice"].astype(str).str.startswith("C")]
    df = df[(df["quantity"] > 0) & (df["price"] > 0)]
    df["event_time"] = pd.to_datetime(df["event_time"])
    df["total_amount"] = df["quantity"] * df["price"]
    return df


df = load_data()

# Sidebar chọn chức năng
st.sidebar.header("Bộ lọc & Chức năng")
option = st.sidebar.radio(
    "Chọn góc nhìn phân tích:",
    ["Tổng quan & Cohort Retention", "Phân khúc khách hàng RFM", "Đề xuất hành động"],
)

if option == "Tổng quan & Cohort Retention":
    st.subheader("1. Ma trận tỷ lệ giữ chân khách hàng (Cohort Retention)")

    df["event_month"] = df["event_time"].dt.to_period("M")
    df["cohort_month"] = (
        df.groupby("user_id")["event_time"].transform("min").dt.to_period("M")
    )

    year_diff = df["event_month"].dt.year - df["cohort_month"].dt.year
    month_diff = df["event_month"].dt.month - df["cohort_month"].dt.month
    df["cohort_index"] = year_diff * 12 + month_diff + 1

    cohort_data = (
        df.groupby(["cohort_month", "cohort_index"])["user_id"]
        .nunique()
        .reset_index()
    )
    cohort_counts = cohort_data.pivot(
        index="cohort_month", columns="cohort_index", values="user_id"
    )
    retention_matrix = cohort_counts.divide(cohort_counts.iloc[:, 0], axis=0)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(retention_matrix, annot=True, fmt=".0%", cmap="YlGnBu", ax=ax)
    plt.title("Cohort Retention Matrix (%)")
    st.pyplot(fig)

elif option == "Phân khúc khách hàng RFM":
    st.subheader("2. Phân loại nhóm khách hàng bằng mô hình RFM")

    max_date = df["event_time"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("user_id")
        .agg(
            {
                "event_time": lambda x: (max_date - x.max()).days,
                "invoice": "nunique",
                "total_amount": "sum",
            }
        )
        .reset_index()
    )
    rfm.columns = ["user_id", "recency", "frequency", "monetary"]

    rfm["r_score"] = pd.qcut(rfm["recency"], 4, labels=[4, 3, 2, 1])
    rfm["f_score"] = pd.qcut(
        rfm["frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]
    )
    rfm["m_score"] = pd.qcut(rfm["monetary"], 4, labels=[1, 2, 3, 4])

    def segment_user(row):
        r, f, m = int(row["r_score"]), int(row["f_score"]), int(row["m_score"])
        if r >= 3 and f >= 3 and m >= 3:
            return "VIP (Khách ruột)"
        elif r >= 3 and (f < 3 or m < 3):
            return "Khách mới / Tiềm năng"
        elif r < 3 and f >= 3 and m >= 3:
            return "Khách sắp lặn (At-Risk)"
        else:
            return "Khách đã rời bỏ"

    rfm["segment"] = rfm.apply(segment_user, axis=1)

    col1, col2 = st.columns(2)
    with col1:
        st.write("### Tỷ lệ số lượng khách theo nhóm")
        fig1, ax1 = plt.subplots()
        rfm["segment"].value_counts().plot(
            kind="pie", autopct="%1.1f%%", ax=ax1, cmap="Set2"
        )
        st.pyplot(fig1)

    with col2:
        st.write("### Đóng góp doanh thu theo nhóm")
        rev_per_seg = rfm.groupby("segment")["monetary"].sum()
        fig2, ax2 = plt.subplots()
        rev_per_seg.plot(kind="bar", ax=ax2, color="skyblue")
        st.pyplot(fig2)

else:
    st.subheader("3. Đề xuất hành động kinh doanh thực tế")
    st.success(
        "🎯 **Đề xuất 1 (Gửi voucher kích hoạt lại ở ngày thứ 45):** Tỷ lệ khách bỏ đi mạnh nhất ở tháng 2. Cần gửi email/tin nhắn tặng ưu đãi 15% vào khoảng ngày 40–50 sau khi mua đơn đầu."
    )
    st.info(
        "⭐ **Đề xuất 2 (Đặc quyền cho nhóm Khách ruột VIP):** Nhóm VIP gánh hơn 60% doanh thu. Cần tạo chính sách tích điểm, CSKH riêng thay vì xả voucher giảm giá tràn lan làm sụt giảm lợi nhuận."
    )