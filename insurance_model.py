import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression 
import matplotlib.pyplot as plt
df = pd.read_csv("insurance.csv")

x=df[['age','bmi']]
y=df['charges']
x_train,x_test,y_train,y_test=train_test_split(
    x,y,test_size=0.2,random_state=42
)
model=LinearRegression()
model.fit(x_train,y_train)
pred=model.predict(x_test)
x1=df["age"]
x2=df["bmi"]

y=df["charges"]
x1_range = np.linspace(x1.min(), x1.max(), 10)
x2_range = np.linspace(x2.min(), x2.max(), 10)

X1_grid, X2_grid = np.meshgrid(x1_range, x2_range)
Y_pred = model.predict(np.column_stack((X1_grid.ravel(), X2_grid.ravel())))
Y_pred = Y_pred.reshape(X1_grid.shape)
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(x1, x2, y, color='red', s=50, label='Actual Data')
surf = ax.plot_surface(X1_grid, X2_grid, Y_pred, alpha=0.4, cmap='viridis')
ax.set_xlabel("Age")
ax.set_ylabel("bmi")
ax.set_zlabel("Charges")
ax.set_title("Income Prediction Plane vs Actual Data")
plt.legend()
plt.show()