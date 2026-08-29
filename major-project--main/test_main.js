const e = require('electron');
const fs = require('fs');
fs.writeFileSync('C:\\caira\\electron_test_result.txt', 
  'type: ' + typeof e + '\n' +
  'isObj: ' + (typeof e === 'object') + '\n' +
  (typeof e === 'object' ? 'app: ' + typeof e.app : 'val: ' + String(e).substr(0,80)) + '\n' +
  'process.versions.electron: ' + process.versions.electron + '\n'
);
if (typeof e === 'object' && e.app) {
  e.app.whenReady().then(() => {
    fs.appendFileSync('C:\\caira\\electron_test_result.txt', 'APP READY\n');
    e.app.quit();
  });
} else {
  process.exit(0);
}
