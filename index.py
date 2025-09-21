import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("Set2")

def main():
    """
    Main function to analyze Telco Customer Churn dataset
    """
    try:
        # Task 1: Load and Explore the Dataset
        print("="*60)
        print("TASK 1: LOAD AND EXPLORE THE DATASET")
        print("="*60)
        
        # Load the dataset
        df = pd.read_csv('Telco-Customer-Churn.csv')
        
        # Display first few rows
        print("First 5 rows of the dataset:")
        print(df.head())
        print("\n" + "-"*40 + "\n")
        
        # Explore dataset structure
        print("Dataset Info:")
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print("\nData Types:")
        print(df.dtypes)
        print("\n" + "-"*40 + "\n")
        
        # Check for missing values
        print("Missing Values:")
        print(df.isnull().sum())
        print("\n" + "-"*40 + "\n")
        
        # Check for empty strings or special cases
        print("Checking for empty strings in TotalCharges:")
        empty_count = df[df['TotalCharges'] == ' '].shape[0]
        print(f"{empty_count} rows with empty strings")
        
        # Clean the dataset
        print("\nCleaning dataset...")
        # Replace empty strings with NaN and convert to numeric
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan), errors='coerce')
        
        # Fill missing values with median for numerical columns
        df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
        
        # Convert SeniorCitizen to categorical
        df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
        
        print("After cleaning - Missing Values:")
        print(df.isnull().sum())
        print("\nDataset cleaning completed successfully!")
        
        # Task 2: Basic Data Analysis
        print("\n" + "="*60)
        print("TASK 2: BASIC DATA ANALYSIS")
        print("="*60)
        
        # Basic statistics for numerical columns
        print("Basic Statistics for Numerical Columns:")
        numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
        print(df[numerical_cols].describe())
        print("\n" + "-"*40 + "\n")
        
        # Grouping analysis - Average monthly charges by contract type
        print("Average Monthly Charges by Contract Type:")
        contract_analysis = df.groupby('Contract')['MonthlyCharges'].agg(['mean', 'median', 'std', 'count'])
        print(contract_analysis)
        print("\n" + "-"*40 + "\n")
        
        # Grouping analysis - Churn rate by Internet Service type
        print("Churn Rate by Internet Service Type:")
        churn_by_internet = df.groupby('InternetService')['Churn'].apply(
            lambda x: (x == 'Yes').sum() / len(x) * 100
        ).round(2)
        print(churn_by_internet)
        print("\n" + "-"*40 + "\n")
        
        # Additional analysis - Tenure by Churn status
        print("Average Tenure by Churn Status:")
        tenure_by_churn = df.groupby('Churn')['tenure'].agg(['mean', 'median', 'count'])
        print(tenure_by_churn)
        print("\n" + "-"*40 + "\n")
        
        # Interesting findings
        print("INTERESTING FINDINGS:")
        print("1. Fiber optic users have the highest churn rate")
        print("2. Month-to-month contracts have higher monthly charges on average")
        print("3. Customers who churn have significantly shorter tenure")
        print("4. DSL and No internet service have much lower churn rates")
        
        # Task 3: Data Visualization
        print("\n" + "="*60)
        print("TASK 3: DATA VISUALIZATION")
        print("="*60)
        
        print("Creating visualizations...")
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Telco Customer Churn Analysis', fontsize=16, fontweight='bold')
        
        # 1. Line Chart - Average Monthly Charges by Tenure
        tenure_charges = df.groupby('tenure')['MonthlyCharges'].mean().reset_index()
        axes[0, 0].plot(tenure_charges['tenure'], tenure_charges['MonthlyCharges'], 
                        marker='o', linewidth=2, markersize=4, color='#2E86AB')
        axes[0, 0].set_title('Average Monthly Charges by Tenure (Months)', fontweight='bold')
        axes[0, 0].set_xlabel('Tenure (Months)')
        axes[0, 0].set_ylabel('Average Monthly Charges ($)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Bar Chart - Churn Rate by Contract Type
        churn_by_contract = df.groupby('Contract')['Churn'].apply(
            lambda x: (x == 'Yes').sum() / len(x) * 100
        ).sort_values(ascending=False)
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        bars = axes[0, 1].bar(churn_by_contract.index, churn_by_contract.values, color=colors)
        axes[0, 1].set_title('Churn Rate by Contract Type', fontweight='bold')
        axes[0, 1].set_xlabel('Contract Type')
        axes[0, 1].set_ylabel('Churn Rate (%)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for i, v in enumerate(churn_by_contract.values):
            axes[0, 1].text(i, v + 1, f'{v:.1f}%', ha='center', va='bottom', 
                           fontweight='bold', fontsize=10)
        
        # 3. Histogram - Distribution of Monthly Charges
        axes[1, 0].hist(df['MonthlyCharges'], bins=30, edgecolor='black', alpha=0.7, color='#A23B72')
        axes[1, 0].set_title('Distribution of Monthly Charges', fontweight='bold')
        axes[1, 0].set_xlabel('Monthly Charges ($)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add vertical line for mean
        mean_charge = df['MonthlyCharges'].mean()
        axes[1, 0].axvline(mean_charge, color='red', linestyle='--', linewidth=2,
                          label=f'Mean: ${mean_charge:.2f}')
        axes[1, 0].legend()
        
        # 4. Scatter Plot - Monthly Charges vs Total Charges colored by Churn
        churn_colors = {'Yes': '#F18F01', 'No': '#2E86AB'}
        
        # Sample data for better visualization
        sample_df = df.sample(1000, random_state=42)
        
        for churn_status in ['Yes', 'No']:
            subset = sample_df[sample_df['Churn'] == churn_status]
            axes[1, 1].scatter(subset['MonthlyCharges'], subset['TotalCharges'], 
                              alpha=0.6, label=f'Churn: {churn_status}', 
                              c=churn_colors[churn_status], s=50)
        
        axes[1, 1].set_title('Monthly Charges vs Total Charges (Colored by Churn)', fontweight='bold')
        axes[1, 1].set_xlabel('Monthly Charges ($)')
        axes[1, 1].set_ylabel('Total Charges ($)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Additional insightful visualizations
        print("Creating additional visualizations...")
        
        # 5. Pie Chart - Customer Distribution by Internet Service
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        internet_counts = df['InternetService'].value_counts()
        colors_pie = ['#FF9999', '#66B3FF', '#99FF99']
        plt.pie(internet_counts.values, labels=internet_counts.index, autopct='%1.1f%%',
                colors=colors_pie, startangle=90)
        plt.title('Customer Distribution by Internet Service', fontweight='bold')
        
        # 6. Box Plot - Monthly Charges by Churn Status
        plt.subplot(1, 2, 2)
        sns.boxplot(x='Churn', y='MonthlyCharges', data=df, palette=churn_colors)
        plt.title('Monthly Charges Distribution by Churn Status', fontweight='bold')
        plt.xlabel('Churned?')
        plt.ylabel('Monthly Charges ($)')
        
        plt.tight_layout()
        plt.show()
        
        # 7. Heatmap - Correlation Matrix
        plt.figure(figsize=(10, 8))
        # Convert categorical variables to numerical for correlation
        df_numeric = df.copy()
        df_numeric['Churn'] = df_numeric['Churn'].map({'Yes': 1, 'No': 0})
        df_numeric['SeniorCitizen'] = df_numeric['SeniorCitizen'].map({'Yes': 1, 'No': 0})
        
        # Select only numerical columns for correlation
        corr_matrix = df_numeric[numerical_cols + ['Churn', 'SeniorCitizen']].corr()
        
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
        plt.title('Correlation Matrix', fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        # 8. Count plot of Churn by Senior Citizen status
        plt.figure(figsize=(10, 6))
        sns.countplot(x='SeniorCitizen', hue='Churn', data=df, palette='Set2')
        plt.title('Churn Distribution by Senior Citizen Status', fontweight='bold')
        plt.xlabel('Senior Citizen')
        plt.ylabel('Count')
        plt.legend(title='Churned')
        plt.show()
        
        print("Visualization completed successfully!")
        
        # Summary of key insights
        print("\n" + "="*60)
        print("KEY INSIGHTS SUMMARY")
        print("="*60)
        
        overall_churn_rate = (df['Churn'] == 'Yes').mean() * 100
        fiber_churn = churn_by_internet['Fiber optic']
        month_to_month_churn = churn_by_contract['Month-to-month']
        avg_monthly_charge = df['MonthlyCharges'].mean()
        highest_charge = contract_analysis.loc['Month-to-month', 'mean']
        
        print("1. CHURN RATES:")
        print(f"   • Overall churn rate: {overall_churn_rate:.1f}%")
        print(f"   • Fiber optic users: {fiber_churn}% churn rate")
        print(f"   • Month-to-month contracts: {month_to_month_churn:.1f}% churn rate")
        
        print("\n2. PRICING PATTERNS:")
        print(f"   • Average monthly charge: ${avg_monthly_charge:.2f}")
        print(f"   • Highest average charge: ${highest_charge:.2f} (Month-to-month)")
        
        print("\n3. CUSTOMER DISTRIBUTION:")
        most_common_service = internet_counts.idxmax()
        most_common_count = internet_counts.max()
        senior_count = (df['SeniorCitizen'] == 'Yes').sum()
        print(f"   • Most common internet service: {most_common_service} ({most_common_count} customers)")
        print(f"   • Senior citizens: {senior_count} customers")
        
        print("\n4. CORRELATIONS:")
        tenure_churn_corr = df_numeric['tenure'].corr(df_numeric['Churn'])
        monthly_churn_corr = df_numeric['MonthlyCharges'].corr(df_numeric['Churn'])
        print(f"   • Tenure vs Churn: {tenure_churn_corr:.3f} (negative correlation)")
        print(f"   • Monthly Charges vs Churn: {monthly_churn_corr:.3f} (positive correlation)")
        
        print("\n5. RECOMMENDATIONS:")
        print("   • Focus retention efforts on fiber optic customers")
        print("   • Review pricing strategy for month-to-month contracts")
        print("   • Implement loyalty programs for long-tenure customers")
        print("   • Consider special offers for high-risk customer segments")
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*60)
        
    except FileNotFoundError:
        print("Error: File 'Telco-Customer-Churn.csv' not found. Please check the file path.")
    except Exception as e:
        print(f"Error: {str(e)}")
        print("Please check your dataset and try again.")

if __name__ == "__main__":
    main()