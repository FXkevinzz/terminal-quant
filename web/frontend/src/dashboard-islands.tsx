import type { ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import AtasLiveWidget from './components/AtasLiveWidget'
import GlobalSummaryWidget from './components/GlobalSummaryWidget'
import OptionsFlowWidget from './components/OptionsFlowWidget'
import PriceChartIsland from './components/PriceChartIsland'
import PreMarketSummaryWidget from './components/PreMarketSummaryWidget'
import QuantSignalsWidget from './components/QuantSignalsWidget'
import ScorecardWidget from './components/ScorecardWidget'
import WhatIfSliders from './components/WhatIfSliders'
import './dashboard-islands.css'

function mountIsland(containerId: string, widget: ReactNode) {
  const host = document.getElementById(containerId)
  if (!host || host.shadowRoot) {
    return
  }

  const shadowRoot = host.attachShadow({ mode: 'open' })
  const stylesheet = document.createElement('link')
  stylesheet.rel = 'stylesheet'
  stylesheet.href = '/static/dashboard-islands.css'

  const root = document.createElement('div')
  shadowRoot.append(stylesheet, root)
  createRoot(root).render(widget)
}

mountIsland('react-scorecard-root', <ScorecardWidget />)
mountIsland('react-what-if-root', <WhatIfSliders />)
mountIsland('react-options-flow-root', <OptionsFlowWidget />)
mountIsland('react-price-chart-root', <PriceChartIsland />)
mountIsland('react-quant-signals-root', <QuantSignalsWidget />)
mountIsland('react-global-summary-root', <GlobalSummaryWidget />)
mountIsland('react-premarket-summary-root', <PreMarketSummaryWidget />)
mountIsland('react-atas-live-root', <AtasLiveWidget />)
