import { render, screen } from "@testing-library/react";

jest.mock(
  "react-router-dom",
  () => ({
    BrowserRouter: ({ children }) => <div>{children}</div>,
    Routes: ({ children }) => <div>{children}</div>,
    Route: () => null,
    Navigate: () => null,
    NavLink: ({ children, to }) => <a href={to}>{children}</a>,
    useNavigate: () => jest.fn(),
  }),
  { virtual: true }
);

jest.mock("axios", () => ({
  create: () => ({
    get: jest.fn().mockResolvedValue({ data: false }),
    post: jest.fn().mockResolvedValue({ data: {} }),
  }),
}));

import App from "./App";

test("renders ML Automate navbar steps", () => {
  render(<App />);
  expect(screen.getByText(/Upload/i)).toBeInTheDocument();
  expect(screen.getByText(/Analysis/i)).toBeInTheDocument();
  expect(screen.getByText(/Preprocess/i)).toBeInTheDocument();
  expect(screen.getByText(/Train/i)).toBeInTheDocument();
  expect(screen.getByText(/Finetune/i)).toBeInTheDocument();
  expect(screen.getByText(/Predict/i)).toBeInTheDocument();
});
