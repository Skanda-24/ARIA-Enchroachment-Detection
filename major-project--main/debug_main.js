const path = require('path');
const { spawn } = require('child_process');
const http = require('http');

console.log('process.type:', process.type);
console.log('process.versions.electron:', process.versions?.electron);

const e = require('electron');
console.log('typeof require(electron):', typeof e);
console.log('value:', JSON.stringify(e).substring(0, 100));
