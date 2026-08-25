import { BrowserRouter, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import Overview from "./pages/Overview";
import Events from "./pages/Events";
import EventDetail from "./pages/EventDetail";
import Performance from "./pages/Performance";
import DataQuality from "./pages/DataQuality";
import Experiments from "./pages/Experiments";
import Live from "./pages/Live";

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Overview />} />
          <Route path="events" element={<Events />} />
          <Route path="events/:eventId" element={<EventDetail />} />
          <Route path="performance" element={<Performance />} />
          <Route path="data-quality" element={<DataQuality />} />
          <Route path="experiments" element={<Experiments />} />
          <Route path="live" element={<Live />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
