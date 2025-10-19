import { torch } from './dist/index.js';

const t1 = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]]);
console.log("Shape:", t1.shape);
console.log("toArray:", t1.toArray());
