import React, { useState, useEffect } from "react";
import * as tf from "@tensorflow/tfjs";

// --- ELECTRONICS PRODUCT LIST ---
const PRODUCT_NAMES = [
  "High-End 4K Monitor",
  "Wireless Mechanical Keyboard",
  "Noise-Cancelling Earbuds",
  "Portable SSD 1TB (External)",
  "USB-C Docking Station (10-in-1)",
  "Smart LED Desk Lamp",
  "Adjustable Laptop Stand",
  "Ergonomic Vertical Mouse",
  "Premium HDMI 2.1 Cable (6ft)",
  "Rechargeable AA Batteries (4-pack)",
  "Mesh Wi-Fi Router (Tri-Band)",
  "Universal Laptop Charger",
  "Foldable Over-Ear Headphones",
  "Portable Power Bank 20,000mAh"
];

// --- Data Simulation (Mocking the API) ---
const fetchProductData = () => {
  const products = [];
  for (let i = 1; i <= 100; i++) {
    const nameIndex = Math.floor(Math.random() * PRODUCT_NAMES.length);
    products.push({
      id: i,
      name: PRODUCT_NAMES[nameIndex],
      stock: Math.floor(Math.random() * 100),
      avgSales: Math.floor(Math.random() * 50) + 1,
      leadTime: Math.floor(Math.random() * 7) + 1,
    });
  }
  return products;
};

export default function InventoryPredictor() {
  const [products, setProducts] = useState([]);
  const [predictions, setPredictions] = useState({});
  const [isModelTrained, setIsModelTrained] = useState(false);
  const [status, setStatus] = useState("Initializing...");

  // Calculate the number of reorders for the KPI card
  const reorderCount = Object.values(predictions).filter(p => p === "Reorder").length;

  useEffect(() => {
    const data = fetchProductData();
    setProducts(data);
    trainModel();
  }, []);

  // --- Model Training ---
  const trainModel = async () => {
    setStatus("Training Model...");
    const trainInputs = tf.tensor2d([
      [10, 5, 3], [50, 5, 3], [5, 10, 2], [100, 10, 2], 
      [20, 50, 3], [5, 30, 5], [15, 40, 4], [8, 60, 2]
    ]);
    const trainOutputs = tf.tensor2d([
      [1], [0], [1], [0], [0], [1], [0], [1]
    ]);
    const model = tf.sequential();
    model.add(tf.layers.dense({ inputShape: [3], units: 8, activation: "relu" }));
    model.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));
    model.compile({ optimizer: "adam", loss: "binaryCrossentropy", metrics: ["accuracy"] });
    await model.fit(trainInputs, trainOutputs, { epochs: 200, shuffle: true });
    trainInputs.dispose(); trainOutputs.dispose();
    setStatus("Model Trained! Ready to Predict.");
    setIsModelTrained(true);
    return model;
  };

  // --- Prediction ---
  const handlePredict = async () => {
    if (!isModelTrained) return;
    const model = await trainModel(); 
    setStatus("Running predictions on 100 products...");
    const newPredictions = {};

    for (const product of products) {
      const input = tf.tensor2d([[product.stock, product.avgSales, product.leadTime]]);
      const result = model.predict(input); 
      const data = await result.data();
      newPredictions[product.id] = data[0] > 0.5 ? "Reorder" : "OK";
      input.dispose();
    }

    setPredictions(newPredictions);
    setStatus("Predictions Complete");
    model.dispose();
  };

  // --- Theme Definition and Style Helpers ---
  const theme = {
    primaryBg: "#0f0f0f", cardBg: "#1c1c1c", textColor: "#f0f0f0", 
    accentColor: "#4fc3f7", reorderColor: "#ff4444", successColor: "#00cc99", 
    kpiBg: "#252525" 
  };
  
  const basePadding = "15px";
  const tableHeaderStyle = { padding: basePadding, textAlign: "center", textTransform: "uppercase", fontSize: "0.8em" };
  const tableCellStyle = { padding: basePadding, textAlign: "center" };

  const kpiCardStyle = (bgColor, borderColor) => ({
      backgroundColor: bgColor, 
      padding: "20px", 
      borderRadius: "8px", 
      boxShadow: "0 4px 8px rgba(0, 0, 0, 0.3)",
      borderLeft: `5px solid ${borderColor}`,
      flex: 1,
      textAlign: "left"
  });

  // --- Professional Dashboard UI ---
  return (
    <div style={{ 
        padding: "50px", fontFamily: "'Segoe UI', Roboto, Arial, sans-serif", 
        backgroundColor: theme.primaryBg, color: theme.textColor, minHeight: "100vh",
        boxSizing: "border-box"
    }}>
      <h1 style={{ color: theme.accentColor, fontSize: "2.5em", borderBottom: `2px solid ${theme.cardBg}`, paddingBottom: "10px" }}>
        💻 Electronics Inventory Forecast
      </h1>
      <p style={{ color: theme.textColor, opacity: 0.7, marginBottom: "30px" }}>
        Real-time Reorder Predictions (TensorFlow.js)
      </p>
      
      {/* --- KPI Cards Section (Professional Metrics) --- */}
      <div style={{ display: "flex", gap: "20px", marginBottom: "40px" }}>
        {/* KPI 1: Total Products */}
        <div style={kpiCardStyle(theme.kpiBg, theme.accentColor)}>
            <p style={{ margin: 0, fontSize: "0.9em", color: theme.textColor }}>TOTAL PRODUCTS</p>
            <h2 style={{ margin: "5px 0 0 0", fontSize: "2.0em", color: theme.accentColor }}>{products.length}</h2>
        </div>

        {/* KPI 2: Reorder Count */}
        <div style={kpiCardStyle(theme.kpiBg, theme.reorderColor)}>
            <p style={{ margin: 0, fontSize: "0.9em", color: theme.textColor }}>IMMEDIATE REORDER SUGGESTED</p>
            <h2 style={{ margin: "5px 0 0 0", fontSize: "2.0em", color: theme.reorderColor }}>{reorderCount}</h2>
        </div>

        {/* KPI 3: Model Status */}
        <div style={kpiCardStyle(theme.kpiBg, theme.successColor)}>
            <p style={{ margin: 0, fontSize: "0.9em", color: theme.textColor }}>MODEL STATUS</p>
            <h2 style={{ margin: "5px 0 0 0", fontSize: "2.0em", color: theme.successColor }}>
                {isModelTrained ? "✓ READY" : status.toUpperCase()}
            </h2>
        </div>
      </div>

      {/* --- Controls and Dashboard Title --- */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "20px" }}>
        <h2 style={{ margin: 0, color: theme.textColor }}>Reorder Suggestions List</h2>
        <button 
          onClick={handlePredict} 
          disabled={!isModelTrained}
          style={{ 
              padding: "10px 25px", 
              background: `linear-gradient(90deg, ${theme.accentColor} 0%, #03a9f4 100%)`, 
              color: theme.primaryBg, border: "none", borderRadius: "5px",
              cursor: isModelTrained ? "pointer" : "not-allowed",
              fontSize: "15px", fontWeight: "bold", boxShadow: "0 4px 8px rgba(0, 0, 0, 0.3)",
          }}
        >
          RUN PREDICTION
        </button>
      </div>

      {/* Product Table */}
      <table 
        style={{ borderCollapse: "collapse", width: "100%", borderRadius: "8px", overflow: "hidden", boxShadow: "0 4px 15px rgba(0, 0, 0, 0.4)" }}
      >
        <thead style={{ backgroundColor: theme.cardBg, borderBottom: `2px solid ${theme.accentColor}` }}>
          <tr>
            <th style={{ ...tableHeaderStyle, textAlign: "left", width: "30%" }}>PRODUCT NAME</th>
            <th style={tableHeaderStyle}>STOCK (I)</th>
            <th style={tableHeaderStyle}>AVG SALES (S/WK)</th>
            <th style={tableHeaderStyle}>LEAD TIME (L)</th>
            <th style={tableHeaderStyle}>PREDICTION</th>
          </tr>
        </thead>
        <tbody>
          {products.map((p, index) => (
            <tr 
              key={p.id} 
              style={{ backgroundColor: index % 2 === 0 ? theme.cardBg : theme.primaryBg, }}
            >
              <td style={{ ...tableCellStyle, textAlign: "left", color: theme.accentColor }}>{p.name}</td>
              <td style={tableCellStyle}>{p.stock}</td>
              <td style={tableCellStyle}>{p.avgSales}</td>
              <td style={tableCellStyle}>{p.leadTime} days</td>
              <td style={tableCellStyle}>
                <span style={{
                    padding: "6px 12px",
                    borderRadius: "20px",
                    fontWeight: "bold",
                    fontSize: "0.9em",
                    backgroundColor: predictions[p.id] === "Reorder" ? theme.reorderColor : theme.successColor,
                    color: theme.primaryBg 
                }}>
                    {predictions[p.id] || "PENDING"}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}