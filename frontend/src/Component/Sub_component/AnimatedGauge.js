import React, { useEffect, useState } from "react";
import { Gauge, gaugeClasses } from "@mui/x-charts/Gauge";

function AnimatedGauge({ target = 0, width = 140, height = 120, color = "#4f46e5", suffix = "%" }) {
  const safeTarget = Number.isFinite(Number(target))
    ? Math.max(0, Math.min(100, Number(target)))
    : 0;
  const [value, setValue] = useState(0);

  useEffect(() => {
    let frameId;
    let start = null;
    const duration = 700;

    const animate = (timestamp) => {
      if (!start) start = timestamp;
      const progress = Math.min((timestamp - start) / duration, 1);
      setValue(progress * safeTarget);
      if (progress < 1) {
        frameId = requestAnimationFrame(animate);
      }
    };

    frameId = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(frameId);
  }, [safeTarget]);

  return (
    <Gauge
      width={width}
      height={height}
      value={value}
      startAngle={-100}
      endAngle={100}
      text={`${value.toFixed(1)}${suffix}`}
      sx={{
        [`& .${gaugeClasses.valueArc}`]: {
          fill: color,
        },
        [`& .${gaugeClasses.valueText}`]: {
          fontSize: 18,
          fontWeight: 700,
        },
      }}
    />
  );
}

export default AnimatedGauge;
