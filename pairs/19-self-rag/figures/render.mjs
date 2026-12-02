// Renders the README figures: each <figure id> of figures.html, and screenshots of demo/demo.html, to figures/*.png.
// node figures/render.mjs   (needs Playwright with a Chromium or Edge)
import { createRequire } from 'node:module'
import { fileURLToPath, pathToFileURL } from 'node:url'
import path from 'node:path'
const require = createRequire(process.env.PLAYWRIGHT_FROM || import.meta.url)
const { chromium } = require('playwright')
const here = path.dirname(fileURLToPath(import.meta.url))
const browser = await chromium.launch({ channel: process.env.BROWSER || 'msedge' })
const page = await browser.newPage({ deviceScaleFactor: 2, viewport: { width: 1100, height: 900 } })
await page.goto(pathToFileURL(path.join(here, 'figures.html')).href)
for (const id of await page.$$eval('figure', fs => fs.map(f => f.id)))
  await page.locator('#' + id).screenshot({ path: path.join(here, id + '.png') })

const shot = async (hash, name, height = 860) => {
  const demo = await browser.newPage({ deviceScaleFactor: 1.5, viewport: { width: 1280, height }, colorScheme: 'light' })
  await demo.goto(pathToFileURL(path.join(here, '..', 'demo', 'demo.html')).href + hash)
  await demo.waitForTimeout(2200)
  await demo.screenshot({ path: path.join(here, name + '.png'), clip: { x: 0, y: 0, width: 1280, height } })
}
await shot('#scifact/768', 'demo-rank')
await shot('#gen/popqa:251876', 'demo-generation', 1400)
await browser.close()
