import axios from "axios";

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:8000";
// const API_BASE = "http://localhost:8000";

const client = axios.create({
  baseURL: API_BASE,
  timeout: 120000,
});

function extractErrorMessage(error) {
  if (error?.response?.data?.detail) {
    return error.response.data.detail;
  }
  if (error?.response?.data?.error) {
    return error.response.data.error;
  }
  if (error?.message) {
    return error.message;
  }
  return "Request failed.";
}

export default class Server {
  base_URL = API_BASE;

  async test() {
    try {
      const res = await client.get("/test");
      return res.data === true;
    } catch {
      return false;
    }
  }

  async getStatus() {
    const res = await client.get("/status");
    return res.data;
  }

  async resetPipeline() {
    const res = await client.post("/reset_pipeline");
    return res.data;
  }

  // Stage 1: Upload
  async file_upload(formData) {
    try {
      return await client.post("/file_upload", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }

  async loadSample(dataset = "iris") {
    try {
      return await client.post(`/load_sample?dataset=${encodeURIComponent(dataset)}`);
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }

  async data_extract(limit = 200) {
    return await client.get(`/fetch_data?limit=${limit}`);
  }

  // Stage 2: Analysis
  async get_analysis_data() {
    return await client.get("/fetch_analysis_data");
  }

  async getAnalysisSummary() {
    try {
      return await client.get("/analysis_summary");
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }

  // Stage 3: Preprocess
  async preprocessDataExtract() {
    return await client.get("/fetch_preprocess_data");
  }

  async fetch_describe() {
    return await client.get("/fetch_describ");
  }

  async fetch_unique() {
    return await client.get("/fetch_unique");
  }

  async check_null_str() {
    return await client.get("/check_null_str");
  }

  async getPreprocessHistory() {
    return await client.get("/preprocess_history");
  }

  async fetch_preprocess(featureState, selectedPreprocessOption) {
    try {
      return await client.post("/preprocess", {
        col: featureState,
        prepros: selectedPreprocessOption,
      });
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }

  async resetPreprocess() {
    try {
      return await client.post("/reset_preprocess");
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }

  // Stage 4: Model Training
  async fetch_column() {
    return await client.get("/fetch_column");
  }

  async model_build(problem, algorithem, splitValue, target) {
    try {
      return await client.post("/model_build", {
        problem,
        algorithem,
        splitvalue: splitValue,
        target,
      });
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }

  async download_model() {
    return await client.get("/download_model", { responseType: "blob" });
  }

  // Stage 5: Finetuning
  async get_parameter() {
    try {
      return await client.get("/fetch_parameters");
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }

  async finetune_model() {
    try {
      return await client.post("/finetune_model");
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }

  async selectModel(variant) {
    try {
      return await client.post("/select_model", { variant });
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }

  // Stage 6: Prediction
  async get_predict_data() {
    try {
      return await client.get("/fetch_prediction_data");
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }

  async predictSingle(features) {
    try {
      return await client.post("/predict", { features });
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }

  async predictBatch(formData) {
    try {
      return await client.post("/predict_batch", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
    } catch (err) {
      throw new Error(extractErrorMessage(err));
    }
  }
}
