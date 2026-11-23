import './presentation/styles.css';
import { App } from './presentation/App';

window.addEventListener('DOMContentLoaded', async () => {
  const container = document.getElementById('app-container');
  if (!container) {
    throw new Error('Root app-container element not found');
  }

  const app = new App(container);
  await app.start();
});
