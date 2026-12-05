import React, { useState, useEffect, useCallback } from 'react';
import TopoBackground from './components/TopoBackground';
import HomeView from './components/HomeView';
import SentimentAnalysisView from './components/SentimentAnalysisView';
import IntentClassificationView from './components/IntentClassificationView';
import './App.css';

const VALID_PATHS = new Set(['/', '/sentiment', '/intent']);

function getInitialPath() {
  const path = window.location.pathname.replace(/\/+$/, '') || '/';
  return VALID_PATHS.has(path) ? path : '/';
}

export default function App() {
  const [currentPath, setCurrentPath] = useState(getInitialPath);

  useEffect(() => {
    const handlePopState = () => {
      setCurrentPath(getInitialPath());
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  const navigate = useCallback((target) => {
    const pathMap = {
      home: '/',
      '/': '/',
      sentiment: '/sentiment',
      '/sentiment': '/sentiment',
      intent: '/intent',
      '/intent': '/intent',
    };
    const nextPath = pathMap[target] || '/';
    if (nextPath !== currentPath) {
      window.history.pushState({}, '', nextPath);
      setCurrentPath(nextPath);
      window.scrollTo(0, 0);
    }
  }, [currentPath]);

  return (
    <div className="app-layout">
      <TopoBackground
        interval={0.07}
        speed={0.6}
        interactive={true}
        seed={26}
        labels={true}
        style={{
          minHeight: '100vh',
          width: '100%',
          alignItems: 'stretch',
          justifyContent: 'flex-start',
        }}
      >
        <div style={{ position: 'relative', zIndex: 1, flex: 1, display: 'flex', flexDirection: 'column', minWidth: 0 }}>
          {currentPath === '/' && <HomeView onNavigate={navigate} />}
          {currentPath === '/sentiment' && <SentimentAnalysisView onNavigate={navigate} />}
          {currentPath === '/intent' && <IntentClassificationView onNavigate={navigate} />}
        </div>
      </TopoBackground>
    </div>
  );
}
